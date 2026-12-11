"""The J+2 payer: due obligations of tasks on the collector rail are paid from
the collector's stake by transfer_stake, each once, through crashes, dropped
sends, failures, replays, unreadable reads, and stale or second journals; a
dry run signs nothing and writes no journal."""

from __future__ import annotations

import asyncio
import functools
import hashlib
import inspect
import json
import os
import re
from datetime import date, datetime, timezone
from types import SimpleNamespace

import pytest

from reliquary.ledger import obligations as ob
from reliquary.ledger import payout as po
from reliquary.ledger import payout_scan as ps
from reliquary.ledger import watch_proof
from reliquary.validator import corpus_periods as cp

E = 147.60082398718242
COLLECTOR, COLLECTOR_HOT = "5Collector", "5CollectorHot"
PAID, NATIVE = "order-gen-collector", "order-gen-native"
WORK = 23_817                       # ended 2026-11-26: due 2026-11-28 12:00 UTC
PASS_DAY = date(2026, 11, 28)
NOW = datetime(2026, 11, 28, 12, 5, tzinfo=timezone.utc).timestamp()
# This file's timeline is built on a two-day lag (work of 11-26 due 11-28): the lag is a setting, and the one a
# pass pays at is pinned in test_ledger_obligations.
TERMS = ob.PayTerms(lag_days=2)
T0 = cp.period_end(WORK) - 3 * 86_400   # block 0's time in the fake chain


@pytest.fixture(autouse=True)
def _named_accounts(monkeypatch):
    """These chains name accounts ("5ColdA") where the node gives SS58: the scan reads a name as the account it
    names. How the scan reads an account the node gives is tested in ``test_ledger_payout_scan``."""
    monkeypatch.setattr(ps, "account", lambda value: value if isinstance(value, str) and value[:1] == "5" else None)


def _ceilings(*tasks):
    return {task: [ob.Ceiling(miner_alpha_per_period=E, max_price_pool_share_per_token=1e-8)] for task in tasks}


def _ledger(rewards_by_task, *, work=WORK, settled_after=600.0):
    refs = []
    for i, (task, rewards) in enumerate(sorted(rewards_by_task.items())):
        doc = {"task_id": task, "job_id": task, "work_period": work, "rewards_by_hotkey": rewards, "cap": 0.5,
               "budget": 0.5, "max_price_per_token": 1e-8, "tokens": 10**6}
        refs.append(ob.ArchiveRef(task_id=task, work_period=work, entry_period=work + 1, document=doc,
                                  settled_at=cp.period_end(work) + settled_after + i))
    return ob.build_ledger(refs, ceilings=_ceilings(*rewards_by_task), terms=TERMS).obligations


class FakeChain:
    """A chain of 12 s blocks: the collector's stake and nonce, owners, and
    sends that land, fail, are dropped, or land and then raise."""

    def __init__(self, *, stake_rao, owners, head=21_000, on_submit="include"):
        self.head, self.nonce, self.stake = head, 0, stake_rao
        self.owners = {COLLECTOR_HOT: COLLECTOR, **owners}
        self.subnet = ("5Owner", "5OwnerHot")
        self.bad_nonce_reads = 0      # how many nonce reads come back as an RPC error decodes them
        self.unreadable_blocks = False
        self.price_rao = 5_000_000    # 0.005 TAO per alpha
        self.max_weight = None        # the runtime's per-extrinsic limit; None: batches are not sized by weight
        self.blocks: dict[int, list[tuple[str, po.Inclusion]]] = {}
        self.submitted: list[po.SignedBatch] = []
        self.on_submit = on_submit
        self.refuse: set[str] = set()
        self.calls: list[str] = []

    async def finalized_block(self):
        return self.head

    async def collector_stake_rao(self, block):
        return self.stake

    async def payer_nonce(self, block):
        if self.bad_nonce_reads:
            self.bad_nonce_reads -= 1
            return 0
        return self.nonce

    async def subnet_owner(self, block):
        return self.subnet

    async def alpha_price_rao(self, block):
        return self.price_rao

    async def max_extrinsic_weight(self):
        return self.max_weight

    async def hotkey_owner(self, hotkey, block):
        owner = self.owners.get(hotkey)
        return owner(block) if callable(owner) else owner

    async def hotkey_owners(self, hotkeys, block):
        return {hotkey: await self.hotkey_owner(hotkey, block) for hotkey in hotkeys}

    async def block_at(self, at):
        return int((at - T0) // 12)

    async def block_time(self, block):
        return getattr(self, "times", {}).get(block, T0 + 12 * block)

    async def extrinsic_origin(self, extrinsic_hash, block):
        if not any(digest == extrinsic_hash for digest, _ in self.blocks.get(block, [])):
            return None
        return getattr(self, "origins", {}).get(
            extrinsic_hash, {"signer": COLLECTOR, "call": "SubtensorModule.burn_alpha", "nonce": 99})

    async def find_extrinsic(self, extrinsic_hash, first_block, last_block):
        self.calls.append("find_extrinsic")
        if self.unreadable_blocks:
            raise po.ChainReadError(f"block {first_block} could not be fetched")
        for number in range(first_block, last_block + 1):
            for digest, inclusion in self.blocks.get(number, []):
                if digest == extrinsic_hash:
                    return inclusion
        return None

    async def submit(self, signed):
        self.submitted.append(signed)
        if self.on_submit == "reject":
            raise po.PoolRejected("Invalid Transaction")    # the node's pool refused it: never imported
        if self.refuse and isinstance(signed.payload, list) and any(t.coldkey in self.refuse for t in signed.payload):
            self.land(signed, success=False)    # the chain refuses one destination: the whole batch_all reverts
            return
        if self.on_submit == "raise_before":
            raise ConnectionError("dropped before the node had it")
        if self.on_submit in ("include", "fail", "raise_after_include"):
            self.land(signed, success=self.on_submit != "fail")
        if self.on_submit == "raise_after_include":
            raise ConnectionError("dropped after the node had it")

    def land(self, signed, *, success=True, events=None, outcome="from success"):
        self.head += 3
        self.nonce = max(self.nonce, signed.nonce + 1)
        if isinstance(signed.payload, dict):        # a burn_alpha of the collector's stake
            burned = min(signed.payload["burn_rao"], self.stake) if success else 0
            events = events if events is not None else (
                ([{"module": "SubtensorModule", "event": "AlphaBurned",
                   "attributes": [COLLECTOR, COLLECTOR_HOT, burned, 81]}] if success else [])
                + [{"module": "System", "event": "ExtrinsicSuccess" if success else "ExtrinsicFailed",
                    "attributes": {}}])
            self.stake -= burned
            self.blocks.setdefault(self.head, []).append(
                (signed.extrinsic_hash, po.Inclusion(block_number=self.head, block_hash=f"0x{self.head:064x}",
                                                     success=success if outcome == "from success" else outcome,
                                                     events=tuple(events), fee_rao=90_000)))
            return
        transfers = signed.payload
        if events is None:
            events = ([{"module": "SubtensorModule", "event": "StakeTransferred",
                        "attributes": [COLLECTOR, t.coldkey, COLLECTOR_HOT, 81, 81, t.amount_rao]} for t in transfers]
                      if success else []) + [{"module": "System",
                                              "event": "ExtrinsicSuccess" if success else "ExtrinsicFailed",
                                              "attributes": {}}]
        if success:
            self.stake -= sum(t.amount_rao for t in transfers)
        self.blocks.setdefault(self.head, []).append(
            (signed.extrinsic_hash, po.Inclusion(block_number=self.head, block_hash=f"0x{self.head:064x}",
                                                 success=success if outcome == "from success" else outcome,
                                                 events=tuple(events), fee_rao=125_000,
                                                 error=None if success else "{'name': 'InsufficientStake'}")))

    def foreign(self):
        """Another extrinsic signed with the collector's key takes the next nonce."""
        self.head += 1
        self.nonce += 1


class FakeSigner:
    coldkey = COLLECTOR
    weight_per_transfer = 100

    def __init__(self):
        self.signed = []
        self.weighed = []

    async def declared_weight(self, transfers, *, nonce, era_block, era_period):
        self.weighed.append(len(transfers))
        return self.weight_per_transfer * len(transfers), None

    async def sign(self, transfers, *, nonce, era_block, era_period):
        body = json.dumps([[t.coldkey, t.amount_rao, list(t.obligation_ids)] for t in transfers] + [nonce, era_block])
        signed = po.SignedBatch(extrinsic_hash="0x" + hashlib.sha256(body.encode()).hexdigest(), nonce=nonce,
                                era_block=era_block, era_period=era_period, payload=list(transfers))
        self.signed.append(signed)
        return signed

    async def sign_burn(self, amount_rao, *, nonce, era_block, era_period):
        body = json.dumps(["burn", amount_rao, nonce, era_block])
        signed = po.SignedBatch(extrinsic_hash="0x" + hashlib.sha256(body.encode()).hexdigest(), nonce=nonce,
                                era_block=era_block, era_period=era_period, payload={"burn_rao": amount_rao})
        self.signed.append(signed)
        return signed


def _config(**overrides):
    values = {"netuid": 81, "collector_coldkey": COLLECTOR, "collector_hotkey": COLLECTOR_HOT,
              "min_transfer_rao": 0, "batch_size": 16, "reserve_rao": 0, "era_period": 64}
    values.update(overrides)
    return po.PayoutConfig(**values)


class _EveryAnnouncement:
    """A public index that lists every announcement: what a pass reads once each receipt is published."""

    def __contains__(self, key):
        return True


def _watching(config, now=NOW, *, age=600.0, **said):
    """What ``watch_proof.read`` returns at ``now``, on a monotonic clock that then read 0, when the
    announcement watch observed ``age`` seconds earlier, for ``config``'s collector and payer, in a run created
    the second its step ended; ``said``: what its observation says otherwise."""
    at = float(now) - age
    seen = {"at": at, "at_utc": watch_proof._utc(at), "collector": config.collector_coldkey, "payer": config.payer,
            "block": 20_900, "run_id": 77, "run_attempt": 1, "event": "schedule", "head_sha": "ab" * 20,
            "run_created_at": watch_proof._utc(at),
            "run_url": f"https://github.com/{watch_proof.REPOSITORY}/actions/runs/77",
            "new_announcements": "allowed", "blocked_by": [],
            "verdict_steps": [["New announcements: allowed", "success"]]}
    seen.update(said)
    return {"read_at": float(now), "monotonic_at": 0.0, "github_at": float(now), "clock_skew_seconds": 0.0,
            "source": list(watch_proof.RUNS_URLS),
            "observation": seen, "error": None}


async def _scan_timer(journal, chain, config):
    """What the scan's timer, every 15 minutes, holds before a pass: every block up to the finalized head read,
    from the first one an open batch needs, or up to the first block that cannot be read. Only the blocks that
    hold an extrinsic or an event of their own are read and classified here; how the scan reads each block, by
    hash and linked to the one before it, is tested in ``test_ledger_payout_scan``."""
    collector = str(config.collector_coldkey)
    held, first = ps.coverage(journal, collector), ps.first_needed(journal)
    start = min(x for x in (first, None if held is None else held.start_block, chain.head) if x is not None)
    unread = [n for n in range(start, chain.head + 1) if chain.unreadable_blocks or n in chain.unread]
    cursor = min(unread, default=chain.head + 1) - 1
    if cursor < start:
        return
    done = set() if held is None else set(range(held.start_block, held.cursor_block + 1))
    asked = len(chain.calls)        # what the timer reads is not what the pass reads
    for number in sorted(n for n in {*chain.blocks, *chain.elsewhere, *chain.blockwide}
                         if start <= n <= cursor and n not in done):
        read = await chain.block_read(number)
        ps._store(journal, collector, [number], [read], [await ps.classify(chain, collector, number, read)])
    del chain.calls[asked:]
    with journal._transaction() as db:
        db.execute("INSERT OR REPLACE INTO payout_scan(collector, start_block, start_hash, cursor_block, cursor_hash, "
                   "updated_at) VALUES(?,?,?,?,?,0)", (collector, start, await chain.block_hash(start), cursor,
                                                      await chain.block_hash(cursor)))


def _pass(obligations, journal, chain, *, execute=True, signer=None, now=NOW, day=PASS_DAY, config=None,
          collector=(PAID,), wait_seconds=600.0, confirm="dry run", plan="dry run",
          receipted=True, unpublished=None, stalled=False, **extra):
    """One pass. Executing confirms, by default, the total and the plan a dry
    run just printed, and marks what its receipt reports once written: what
    an operator (the CLI) does. Every announcement is in the public index
    unless ``published_announcements`` says which are, and the announcement
    watch observed ten minutes before the pass, for its collector and payer,
    unless ``watch`` says what was read. The host's wall clock reads the
    instant of that reading when the pass begins, and its boot clock goes on
    with it, unless ``timer`` says otherwise."""
    extra.setdefault("published_announcements", _EveryAnnouncement())
    extra.setdefault("watch", _watching(config or _config(), now))
    read_at = extra["watch"].get("read_at") if isinstance(extra["watch"], dict) else None
    start = read_at if isinstance(read_at, float) else float(now)
    clock = SimpleNamespace(t=start)
    extra.setdefault("timer", lambda: clock.t - start)

    async def sleep(seconds):
        clock.t += seconds
        chain.head += 0 if stalled else 5     # time passes on the chain too

    if execute and hasattr(chain, "_held") and not journal.read_only:
        asyncio.run(_scan_timer(journal, chain, config or _config()))

    def run(execute, confirm_rao, confirm_plan):
        return asyncio.run(po.run_pass(
            obligations, journal=journal, chain=chain, config=config or _config(), collector_tasks=collector,
            pass_day=day, terms=TERMS, now=now, execute=execute,
            signer=signer or (FakeSigner() if execute else None), confirm_rao=confirm_rao,
            confirm_plan=confirm_plan, wait_seconds=wait_seconds, poll_seconds=12.0, clock=lambda: clock.t,
            sleep=sleep, unpublished=unpublished, **extra))

    if execute and "dry run" in (confirm, plan):
        preview = run(False, None, None)
        confirm = preview["planned"]["rao"] if confirm == "dry run" else confirm
        plan = preview["plan_digest"] if plan == "dry run" else plan
    receipt = run(execute, confirm if execute else None, plan if execute else None)
    if execute and receipted and not journal.read_only:
        journal.mark_receipted(receipt["reported_batch_ids"])
    return receipt


OWNERS = {"5A": "5ColdA", "5B": "5ColdB", "5C": "5ColdC"}


@pytest.fixture()
def journal(tmp_path):
    handle = po.Journal(tmp_path / "payout.sqlite")
    handle.initialise(collector_coldkey=COLLECTOR, netuid=81, nonce=0, reason="a first journal")
    yield handle
    handle.close()


def _states(journal, obligations):
    return {oid: row["state"] for oid, row in journal.rows(o.obligation_id for o in obligations).items()}


# -- a dry run -------------------------------------------------------------------------------------------------------


def test_a_dry_run_plans_and_signs_nothing_and_writes_no_journal(tmp_path):
    obligations = _ledger({PAID: {"5A": 0.01, "5B": 0.02}, NATIVE: {"5C": 0.05}})
    path = tmp_path / "payout.sqlite"
    chain = FakeChain(stake_rao=10**12, owners=OWNERS)
    journal = po.Journal(path, read_only=True)
    receipt = _pass(obligations, journal, chain, execute=False)
    journal.close()
    assert receipt["mode"] == po.MODE_DRY_RUN and not path.exists()
    assert chain.submitted == [] and receipt["batches"] == []
    assert {t["coldkey"] for t in receipt["planned_transfers"]} == {"5ColdA", "5ColdB"}
    # With no journal it knows nothing of what was paid: an execution would stop, and the dry run says so.
    assert "not initialised" in receipt["stopped"] and "no such file" in receipt["stopped"]
    assert receipt["planned"]["rao"] == ob.amount_rao(0.01, E) + ob.amount_rao(0.02, E)
    # The native task's work is the weights': listed, never paid here.
    assert receipt["native_rail"]["obligations"] == 1 and receipt["native_rail"]["rao"] == ob.amount_rao(0.05, E)


def test_a_receipt_says_what_each_planned_obligation_is_valued_under(tmp_path):
    obligations = _ledger({PAID: {"5A": 0.01, "5B": 0.02}, NATIVE: {"5C": 0.05}})
    journal = po.Journal(tmp_path / "payout.sqlite", read_only=True)
    receipt = _pass(obligations, journal, FakeChain(stake_rao=10**12, owners=OWNERS), execute=False)
    journal.close()
    (ceiling,) = _ceilings(PAID)[PAID]
    planned = sorted(oid for t in receipt["planned_transfers"] for oid in t["obligation_ids"])
    # One line for the order: its ceiling as the pass read it, and every obligation planned under it.
    assert receipt["valued_under"] == [{
        "task_id": PAID, "alpha_per_share": E, "rate_source": ob.RATE_FROZEN, "price_ceiling": ceiling.to_dict(),
        "obligations": 2, "rao": receipt["planned"]["rao"], "obligation_ids": planned}]
    assert len(planned) == 2 and receipt["valued_under"][0]["price_ceiling"]["miner_alpha_per_period"] == E


def test_a_receipt_values_under_the_frozen_ceiling_only_an_archive_that_records_its_two_prices(tmp_path):
    input_price = 2.5e-9
    ceiling = ob.Ceiling(miner_alpha_per_period=E, max_price_pool_share_per_token=1e-8,
                         max_price_input_pool_share_per_token=input_price, pricing=ob.PRICING_FIXED)

    def ref(work, rewards, recorded):
        doc = {"task_id": PAID, "job_id": PAID, "work_period": work, "rewards_by_hotkey": rewards, "cap": 0.5,
               "budget": 0.5, "max_price_per_token": 1e-8, "max_price_input_per_token": recorded,
               "input_tokens": 10**6, "tokens": 10**6}
        return ob.ArchiveRef(task_id=PAID, work_period=work, entry_period=work + 1, document=doc,
                             settled_at=cp.period_end(work) + 600)

    # Two periods of one order at the same output price. The second records another input price: it was not
    # settled under the ceiling the registry froze.
    ledger = ob.build_ledger([ref(WORK, {"5A": 0.01}, input_price), ref(WORK - 1, {"5B": 0.02}, input_price * 2)],
                             ceilings={PAID: [ceiling]})
    assert [(a["kind"], a["work_period"]) for a in ledger.anomalies] == [("unvalued", WORK - 1)]
    journal = po.Journal(tmp_path / "payout.sqlite", read_only=True)
    receipt = _pass(ledger.obligations, journal, FakeChain(stake_rao=10**12, owners=OWNERS), execute=False)
    journal.close()
    # The receipt plans, and values under that ceiling, the first period only.
    (line,) = receipt["valued_under"]
    assert (line["obligations"], line["rao"], line["price_ceiling"]) == (1, ob.amount_rao(0.01, E), ceiling.to_dict())
    assert [t["coldkey"] for t in receipt["planned_transfers"]] == ["5ColdA"]
    assert receipt["planned"]["rao"] == ob.amount_rao(0.01, E)


def test_valued_under_has_one_line_per_order_and_ceiling_and_every_planned_obligation_once():
    older = ob.Ceiling(miner_alpha_per_period=140.0, max_price_pool_share_per_token=2e-8, set_at=1.0)
    newer = ob.Ceiling(miner_alpha_per_period=E, max_price_pool_share_per_token=1e-8, set_at=2.0)

    def ref(task, work, price, rewards):
        doc = {"task_id": task, "job_id": task, "work_period": work, "rewards_by_hotkey": rewards, "cap": 0.5,
               "budget": 0.5, "max_price_per_token": price, "tokens": 10**6}
        return ob.ArchiveRef(task_id=task, work_period=work, entry_period=work + 1, document=doc,
                             settled_at=cp.period_end(work) + 600)

    refs = [ref(PAID, WORK, 1e-8, {"5A": 0.01, "5B": 0.02}), ref(PAID, WORK + 1, 2e-8, {"5A": 0.01}),
            ref(NATIVE, WORK, 1e-8, {"5A": 0.03})]
    obligations = ob.build_ledger(refs, ceilings={PAID: [older, newer], NATIVE: [newer]}).obligations
    by_id = {o.obligation_id: o for o in obligations}
    mine = {hotkey: [o for o in obligations if o.hotkey == hotkey] for hotkey in ("5A", "5B")}
    transfers = [po.Transfer(coldkey=f"5Cold{hotkey[-1]}", amount_rao=sum(o.amount_rao for o in found),
                             obligation_ids=tuple(o.obligation_id for o in found)) for hotkey, found in mine.items()]
    lines = po.valued_under(transfers, by_id)
    # Sorted by order, then by rate: the same plan gives the same lines whatever the order of its transfers.
    assert lines == po.valued_under(transfers[::-1], by_id)
    assert [(line["task_id"], line["alpha_per_share"], line["obligations"]) for line in lines] == [
        (PAID, 140.0, 1), (PAID, E, 2), (NATIVE, E, 1)]
    assert [line["price_ceiling"] for line in lines] == [older.to_dict(), newer.to_dict(), newer.to_dict()]
    assert all(line["rate_source"] == ob.RATE_FROZEN for line in lines)
    # Every planned obligation is in one line, once, at its amount.
    assert sorted(oid for line in lines for oid in line["obligation_ids"]) == sorted(by_id)
    assert all(line["obligation_ids"] == sorted(line["obligation_ids"]) for line in lines)
    for line in lines:
        assert line["rao"] == sum(by_id[oid].amount_rao for oid in line["obligation_ids"])
        assert line["obligations"] == len(line["obligation_ids"])
    # A rate that is no ceiling's has a line of its own, and says so.
    given = ob.build_ledger(refs[:1], ceilings={PAID: [newer]},
                            rates=ob.RatePolicy(mode=ob.RATE_FIXED, alpha_per_period=100.0)).obligations
    (line,) = po.valued_under([po.Transfer(coldkey="5ColdA", amount_rao=1,
                                           obligation_ids=tuple(o.obligation_id for o in given))],
                              {o.obligation_id: o for o in given})
    assert (line["price_ceiling"], line["rate_source"], line["alpha_per_share"]) == (None, ob.RATE_FIXED, 100.0)
    assert po.valued_under([], by_id) == []


def test_executing_needs_the_collectors_signer_and_a_writable_journal(tmp_path, journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = FakeChain(stake_rao=10**12, owners=OWNERS)
    with pytest.raises(po.PayoutError):
        asyncio.run(po.run_pass(obligations, journal=journal, chain=chain, config=_config(), collector_tasks=[PAID],
                                pass_day=PASS_DAY, terms=TERMS, now=NOW, execute=True, signer=None))
    stranger = FakeSigner()
    stranger.coldkey = "5Someone"
    with pytest.raises(po.PayoutError):
        _pass(obligations, journal, chain, signer=stranger)
    read_only = po.Journal(tmp_path / "other.sqlite", read_only=True)
    with pytest.raises(po.PayoutError):
        _pass(obligations, read_only, chain)
    read_only.close()
    assert chain.submitted == []


# -- paying once ------------------------------------------------------------------------------------------------------


def test_a_pass_pays_each_obligation_once_and_a_replay_pays_nothing(journal):
    obligations = _ledger({PAID: {"5A": 0.01, "5B": 0.02}})
    chain = FakeChain(stake_rao=10**12, owners=OWNERS)
    first = _pass(obligations, journal, chain)
    assert len(chain.submitted) == 1 and first["paid"]["transfers"] == 2
    assert first["batches"][0]["state"] == po.BATCH_FINALIZED
    assert set(_states(journal, obligations).values()) == {ob.RECONCILED}
    paid = sum(o.amount_rao for o in obligations)
    assert chain.stake == 10**12 - paid and first["paid"]["rao"] == paid
    again = _pass(obligations, journal, chain)
    assert len(chain.submitted) == 1 and again["planned"]["transfers"] == 0
    assert again["already_past_due"]["obligations"] == 2 and chain.stake == 10**12 - paid


def test_only_the_collector_rail_is_ever_paid(journal):
    obligations = _ledger({PAID: {"5A": 0.01}, NATIVE: {"5A": 0.03, "5B": 0.02}})
    chain = FakeChain(stake_rao=10**12, owners=OWNERS)
    receipt = _pass(obligations, journal, chain)
    paid_ids = {oid for b in receipt["batches"] for t in b["transfers"] for oid in t["obligation_ids"]}
    assert paid_ids == {o.obligation_id for o in obligations if o.task_id == PAID}
    assert all(o.obligation_id not in _states(journal, obligations) for o in obligations if o.task_id == NATIVE)


@pytest.mark.parametrize("why", [ob.CLOSING_MISSING, ob.CLOSING_UNREADABLE])
def test_a_contract_order_with_no_valid_closing_is_held_whole_and_only_it(journal, why):
    third = "another-collector-task"
    obligations = _ledger({PAID: {"5A": 0.01, "5B": 0.02}, NATIVE: {"5B": 0.02}, third: {"5C": 0.03}})
    chain = FakeChain(stake_rao=10**12, owners=OWNERS)
    receipt = _pass(obligations, journal, chain, collector=(PAID, third), contract_holds={PAID: why, NATIVE: why},
                    closing_late=(PAID,) if why == ob.CLOSING_MISSING else ())
    held = {o.obligation_id for o in obligations if o.task_id == PAID}
    assert sorted(receipt["held"][why]["obligation_ids"]) == sorted(held) and receipt["held"][why]["obligations"] == 2
    other = ob.CLOSING_UNREADABLE if why == ob.CLOSING_MISSING else ob.CLOSING_MISSING
    assert receipt["held"][other]["obligations"] == 0
    # Only that order: the other collector task is paid, and nothing of the held one is reserved.
    by_task = {o.task_id: o.obligation_id for o in obligations}
    assert sorted(_states(journal, obligations)) == [by_task[third]]
    assert receipt["paid"]["transfers"] == 1 and {t.coldkey for t in chain.submitted[0].payload} == {OWNERS["5C"]}
    assert receipt["contract_closing_late"] == ([PAID] if why == ob.CLOSING_MISSING else [])
    # Once its closing is read, nothing holds it.
    plain = _pass(obligations, journal, chain, collector=(PAID, third))
    assert plain["held"][why]["obligations"] == 0 and plain["contract_closing_late"] == []
    assert {t.coldkey for s in chain.submitted[1:] for t in s.payload} == {OWNERS["5A"], OWNERS["5B"]}


def test_the_pass_and_the_watch_hold_the_same_obligations(journal):
    from reliquary.ledger import plan_check as pc
    from reliquary.ledger import sources

    tasks = {PAID: {"5A": 0.01}, "order-gen-closed": {"5B": 0.02}, "order-gen-corrupt": {"5C": 0.03},
             "order-gen-plain": {"5A": 0.04}}
    refs = _contract_refs({task: rewards for task, rewards in tasks.items() if task != "order-gen-plain"})
    refs += _contract_refs({"order-gen-plain": tasks["order-gen-plain"]})
    refs[-1].document.pop("pricing")
    rails = {task: 0 for task in tasks}
    closings = {"order-gen-closed": ob.Closing(task_id="order-gen-closed", closed_at=cp.period_end(WORK) + 3_600,
                                               residual={})}
    ledger = ob.build_ledger(refs, ceilings=_ceilings(*tasks), closings=closings, rails=rails,
                             contracts=sources.contract_tasks_of(refs), unreadable=["order-gen-corrupt"])
    owners = {**OWNERS, "5C": "5ColdC"}
    receipt = _pass(list(ledger.obligations), journal, FakeChain(stake_rao=10**12, owners=owners),
                    collector=tuple(tasks), contract_holds=ledger.contract_holds)
    by_pass = {oid for why in (ob.CLOSING_MISSING, ob.CLOSING_UNREADABLE)
               for oid in receipt["held"][why]["obligation_ids"]}
    plan = pc.Plan(obligations={o.obligation_id: o for o in ledger.obligations}, rails=rails, owners={},
                   subnet_owner=None, head=1, head_time=NOW, contract_holds=dict(ledger.contract_holds))
    by_watch = {o.obligation_id for o in ledger.obligations
                if (pc._payable_reason(o, plan) or "").endswith("until a valid closing takes its debts")}
    assert by_pass == by_watch == {o.obligation_id for o in ledger.obligations
                                   if o.task_id in (PAID, "order-gen-corrupt")}


def test_a_contract_order_is_held_whatever_its_due_time(journal):
    # Already due for days when the pass runs: still held, so that its closing can take its debts from it.
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = FakeChain(stake_rao=10**12, owners=OWNERS)
    late = _pass(obligations, journal, chain, contract_holds={PAID: ob.CLOSING_MISSING},
                 now=obligations[0].due_at + 9 * 86_400)
    assert late["held"][ob.CLOSING_MISSING]["obligations"] == 1 and chain.submitted == []


def _contract_refs(rewards_by_task, *, work=WORK):
    refs = []
    for i, (task, rewards) in enumerate(sorted(rewards_by_task.items())):
        doc = {"task_id": task, "job_id": task, "work_period": work, "rewards_by_hotkey": rewards, "cap": 0.5,
               "budget": 0.5, "max_price_per_token": 1e-8, "tokens": 10**6, "pricing": "contract"}
        refs.append(ob.ArchiveRef(task_id=task, work_period=work, entry_period=work + 1, document=doc,
                                  settled_at=cp.period_end(work) + 600 + i))
    return refs


def test_contract_order_obligations_are_paid_net_of_offsets(journal):
    refs = _contract_refs({PAID: {"5A": 0.01, "5B": 0.02}})
    closed = cp.period_end(WORK) + 3_600      # after the archive was written, a day before it is announceable
    closings = {PAID: ob.Closing(task_id=PAID, closed_at=closed, residual={"5A": 0.002})}
    ledger = ob.build_ledger(refs, ceilings=_ceilings(PAID), closings=closings, rails={PAID: 0})
    plain = {o.hotkey: o for o in ob.build_ledger(refs, ceilings=_ceilings(PAID)).obligations}
    net = {o.hotkey: o for o in ledger.obligations}
    assert net["5A"].gross_rao == plain["5A"].amount_rao and 0 < net["5A"].offset_rao < plain["5A"].amount_rao
    assert net["5A"].amount_rao == plain["5A"].amount_rao - net["5A"].offset_rao and net["5B"] == plain["5B"]
    chain = FakeChain(stake_rao=10**12, owners=OWNERS)
    receipt = _pass(ledger.obligations, journal, chain)
    assert receipt["paid"]["rao"] == net["5A"].amount_rao + net["5B"].amount_rao
    paid = {t.coldkey: t.amount_rao for s in chain.submitted for t in s.payload}
    assert paid == {OWNERS["5A"]: net["5A"].amount_rao, OWNERS["5B"]: net["5B"].amount_rao}


def test_the_receipt_lists_partly_and_fully_offset_obligations(journal):
    # 5A earned on two days: the earlier one is taken whole (dropped), the later one in part.
    refs = _contract_refs({PAID: {"5A": 0.01}}, work=WORK - 20) + _contract_refs({PAID: {"5A": 0.03, "5B": 0.02}})
    closed = cp.period_end(WORK) + 3_600
    closings = {PAID: ob.Closing(task_id=PAID, closed_at=closed, residual={"5A": 1.0})}
    ledger = ob.build_ledger(refs, ceilings=_ceilings(PAID), closings=closings, rails={PAID: 0})
    plain = {(o.hotkey, o.work_period): o for o in ob.build_ledger(refs, ceilings=_ceilings(PAID)).obligations}
    whole, part = plain[("5A", WORK - 20)], plain[("5A", WORK)]
    assert whole.obligation_id not in {o.obligation_id for o in ledger.obligations}
    receipt = _pass(ledger.obligations, journal, FakeChain(stake_rao=10**12, owners=OWNERS),
                    contract_offsets=ledger.offsets)
    left = {o.obligation_id: o for o in ledger.obligations}[part.obligation_id]
    assert 0 < left.amount_rao < part.amount_rao
    assert sorted(receipt["contract_offsets"], key=lambda r: r["obligation_id"]) == sorted([
        {"obligation_id": whole.obligation_id, "task_id": PAID, "hotkey": "5A", "gross_rao": whole.amount_rao,
         "offset_rao": whole.amount_rao},
        {"obligation_id": part.obligation_id, "task_id": PAID, "hotkey": "5A", "gross_rao": part.amount_rao,
         "offset_rao": left.offset_rao}], key=lambda r: r["obligation_id"])
    assert receipt["paid"]["rao"] == left.amount_rao + plain[("5B", WORK)].amount_rao
    plain_receipt = _pass(ledger.obligations, journal, FakeChain(stake_rao=10**12, owners=OWNERS))
    assert plain_receipt["contract_offsets"] == []


def test_contract_debt_unreconciled_is_gone_from_the_receipt(journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    receipt = _pass(obligations, journal, FakeChain(stake_rao=10**12, owners=OWNERS))
    assert "contract_debt_unreconciled" not in receipt["held"]
    assert set(receipt["held"]) == {"rail_unconfirmed", ob.CLOSING_MISSING, ob.CLOSING_UNREADABLE, "rate_not_frozen",
                                    "amount_changed", "to_subnet_owner", "coldkey_refused"}
    assert "contract_closing_unreadable" not in receipt or receipt["contract_closing_unreadable"] is None
    for gone in ({"contract_tasks": (PAID,)}, {"closing_unreadable": (PAID,)}):
        with pytest.raises(TypeError):
            _pass(obligations, journal, FakeChain(stake_rao=10**12, owners=OWNERS), **gone)


def test_a_send_that_raised_after_landing_is_read_from_the_chain_never_resent(journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = FakeChain(stake_rao=10**12, owners=OWNERS, on_submit="raise_after_include")
    receipt = _pass(obligations, journal, chain)
    assert len(chain.submitted) == 1 and receipt["batches"][0]["state"] == po.BATCH_FINALIZED
    assert set(_states(journal, obligations).values()) == {ob.RECONCILED}


def test_a_crash_after_sending_is_settled_by_the_next_pass_without_resending(journal):
    obligations = _ledger({PAID: {"5A": 0.01, "5B": 0.02}})
    chain = FakeChain(stake_rao=10**12, owners=OWNERS)
    # A pass that died right after sending: reserved, hash kept, sent, never told.
    transfers, _, _ = po.plan_transfers([(o, OWNERS[o.hotkey]) for o in obligations], available_rao=10**12,
                                        min_transfer_rao=0)
    journal.reserve("crashed", PASS_DAY, transfers, {o.obligation_id: o for o in obligations},
                    {o.obligation_id: OWNERS[o.hotkey] for o in obligations})
    signed = asyncio.run(FakeSigner().sign(transfers, nonce=0, era_block=chain.head, era_period=64))
    journal.mark_submitted("crashed", signed)
    chain.land(signed)
    receipt = _pass(obligations, journal, chain)
    assert [b["state"] for b in receipt["recovered"]] == [po.BATCH_FINALIZED]
    assert chain.submitted == [] and receipt["planned"]["transfers"] == 0
    assert set(_states(journal, obligations).values()) == {ob.RECONCILED}


def test_a_prepared_batch_never_signed_is_released_and_paid_once(journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = FakeChain(stake_rao=10**12, owners=OWNERS)
    transfers, _, _ = po.plan_transfers([(o, OWNERS[o.hotkey]) for o in obligations], available_rao=10**12,
                                        min_transfer_rao=0)
    journal.reserve("unsigned", PASS_DAY, transfers, {o.obligation_id: o for o in obligations},
                    {o.obligation_id: OWNERS[o.hotkey] for o in obligations})
    receipt = _pass(obligations, journal, chain)
    assert receipt["recovered"][0]["state"] == po.BATCH_EXPIRED
    assert len(chain.submitted) == 1 and receipt["paid"]["transfers"] == 1


def test_a_dropped_send_waits_for_its_window_then_is_paid_once(journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = FakeChain(stake_rao=10**12, owners=OWNERS, on_submit="drop")
    first = _pass(obligations, journal, chain, wait_seconds=30.0)
    assert first["stopped"] and first["batches"][0]["state"] == po.BATCH_PENDING
    # Still inside its window: the next pass sends nothing new.
    second = _pass(obligations, journal, chain)
    assert second["stopped"] and len(chain.submitted) == 1
    assert set(_states(journal, obligations).values()) == {ob.SUBMITTED}
    # Its window over, it can never land: due again, paid once.
    chain.head += 200
    chain.on_submit = "include"
    third = _pass(obligations, journal, chain)
    assert [b["state"] for b in third["recovered"]] == [po.BATCH_EXPIRED]
    assert len(chain.submitted) == 2 and third["paid"]["transfers"] == 1
    assert chain.stake == 10**12 - obligations[0].amount_rao


def test_a_failed_batch_releases_its_obligations_for_the_next_pass(journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = FakeChain(stake_rao=10**12, owners=OWNERS, on_submit="fail")
    failed = _pass(obligations, journal, chain)
    assert failed["batches"][0]["state"] == po.BATCH_FAILED and failed["paid"]["transfers"] == 0
    assert set(_states(journal, obligations).values()) == {ob.DUE}
    chain.on_submit = "include"
    paid = _pass(obligations, journal, chain)
    assert paid["paid"]["transfers"] == 1 and len(chain.submitted) == 2
    # One failure on chain, one attempt counted.
    assert journal.rows([obligations[0].obligation_id])[obligations[0].obligation_id]["attempts"] == 1


def test_a_nonce_used_by_another_extrinsic_stops_the_payer_and_keeps_the_obligations_held(journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = FakeChain(stake_rao=10**12, owners=OWNERS, on_submit="drop")
    _pass(obligations, journal, chain, wait_seconds=1.0)
    chain.foreign()
    receipt = _pass(obligations, journal, chain)
    assert receipt["recovered"][0]["state"] == po.BATCH_FOREIGN and receipt["stopped"]
    assert len(chain.submitted) == 1
    assert set(_states(journal, obligations).values()) == {ob.SUBMITTED}
    # Every later pass stays stopped until a person decides.
    later = _pass(obligations, journal, chain)
    assert later["stopped"] and "settled by hand" in later["stopped"] and len(chain.submitted) == 1
    (batch,) = journal.needs_person()
    with pytest.raises(po.PayoutError):
        journal.settle_by_hand(batch["batch_id"], landed=False, evidence=" ")
    # A read that no execution of an announcement paid is of a batch whose announcement stood beside another.
    with pytest.raises(po.PayoutError, match="is not settled on a read that no execution paid: its announcement "
                                             "did not stand beside one this journal did not make"):
        journal.settle_by_hand(batch["batch_id"], landed=False, evidence="read", absence={"executions": []})
    journal.settle_by_hand(batch["batch_id"], landed=False, evidence="read the chain: the transfer was never made")
    chain.on_submit = "include"
    resumed = _pass(obligations, journal, chain)
    assert resumed["stopped"] is None and resumed["paid"]["transfers"] == 1 and len(chain.submitted) == 2
    # The other extrinsic spent nonce 0; the payer signed the next one.
    assert [s.nonce for s in chain.submitted] == [0, 1]
    with pytest.raises(po.PayoutError):
        journal.settle_by_hand(batch["batch_id"], landed=True, evidence="twice")
    assert [d["kind"] for d in journal.decisions()] == ["initialise", "settle"]


# -- what is planned --------------------------------------------------------------------------------------------------


def test_funding_goes_oldest_first_and_stops_at_the_first_that_does_not_fit():
    old = _ledger({PAID: {"5A": 0.01}}, work=WORK - 20)
    new = _ledger({PAID: {"5B": 0.001, "5C": 0.02}})
    pairs = [(o, OWNERS[o.hotkey]) for o in old + new]
    room = old[0].amount_rao + ob.amount_rao(0.001, E)
    transfers, deferred, unfunded = po.plan_transfers(pairs, available_rao=room - 1, min_transfer_rao=0)
    # 5A (oldest) fits; 5B and 5C settled together after it: 5B comes first and does not fit, so neither is paid.
    assert [t.coldkey for t in transfers] == ["5ColdA"]
    assert {o.hotkey for o in unfunded} == {"5B", "5C"} and deferred == []


def test_a_destination_that_does_not_fit_whole_is_paid_its_oldest_obligations_that_fit():
    old = _ledger({PAID: {"5A": 0.01}}, work=WORK - 20)
    new = _ledger({PAID: {"5A": 0.02, "5B": 0.001}})
    pairs = [(o, OWNERS[o.hotkey]) for o in old + new]
    transfers, deferred, unfunded = po.plan_transfers(pairs, available_rao=old[0].amount_rao + 5,
                                                      min_transfer_rao=0)
    # 5A's oldest obligation fits, its younger one does not; nothing younger (5B) overtakes it.
    assert [(t.coldkey, t.obligation_ids) for t in transfers] == [("5ColdA", (old[0].obligation_id,))]
    assert {o.obligation_id for o in unfunded} == {o.obligation_id for o in new}
    # The part that fits must reach the floor.
    transfers, deferred, unfunded = po.plan_transfers(pairs, available_rao=old[0].amount_rao + 5,
                                                      min_transfer_rao=old[0].amount_rao + 1)
    assert transfers == [] and len(unfunded) == 2 and [o.hotkey for o in deferred] == ["5B"]


def test_the_reserve_is_never_paid_out(journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = FakeChain(stake_rao=obligations[0].amount_rao + 10, owners=OWNERS)
    receipt = _pass(obligations, journal, chain, config=_config(reserve_rao=11))
    assert receipt["planned"]["transfers"] == 0 and receipt["unfunded"]["obligations"] == 1 and not chain.submitted


def test_a_destination_owed_under_the_minimum_waits_and_adds_up(journal):
    day_one = _ledger({PAID: {"5A": 0.01}})
    config = _config(min_transfer_rao=day_one[0].amount_rao + 1)
    chain = FakeChain(stake_rao=10**12, owners=OWNERS)
    first = _pass(day_one, journal, chain, config=config)
    assert first["deferred_below_minimum"]["obligations"] == 1 and not chain.submitted
    day_two = day_one + _ledger({PAID: {"5A": 0.01}}, work=WORK + 20)
    second = _pass(day_two, journal, chain, config=config, now=NOW + 86_400, day=date(2026, 11, 29))
    assert second["paid"]["transfers"] == 1 and second["paid"]["rao"] == sum(o.amount_rao for o in day_two)
    assert len(second["batches"][0]["transfers"][0]["obligation_ids"]) == 2


def test_the_destination_is_the_owner_at_the_end_of_the_work_and_is_kept_for_retries(journal):
    obligations = _ledger({PAID: {"5A": 0.01}}, settled_after=6 * 3600)
    worked_block = int((obligations[0].earn_at - T0) // 12)
    # Sold between the end of the work and the settlement: the seller's coldkey did the work.
    owners = {"5A": lambda block: "5ColdThen" if block <= worked_block else "5ColdNow"}
    chain = FakeChain(stake_rao=10**12, owners=owners, on_submit="fail")
    failed = _pass(obligations, journal, chain)
    assert failed["batches"][0]["transfers"][0]["coldkey"] == "5ColdThen"
    chain.owners = {**chain.owners, "5A": "5ColdLater"}
    chain.on_submit = "include"
    paid = _pass(obligations, journal, chain)
    assert paid["batches"][0]["transfers"][0]["coldkey"] == "5ColdThen"


def test_a_hotkey_without_an_owner_is_not_paid(journal):
    obligations = _ledger({PAID: {"5A": 0.01, "5Gone": 0.01}})
    chain = FakeChain(stake_rao=10**12, owners=OWNERS)
    receipt = _pass(obligations, journal, chain)
    assert receipt["ownerless"]["obligations"] == 1 and receipt["paid"]["transfers"] == 1


def test_more_transfers_than_a_batch_holds_go_in_batches_with_the_next_nonce_each(journal):
    hotkeys = {f"5H{i}": 0.001 * (i + 1) for i in range(5)}
    obligations = _ledger({PAID: hotkeys})
    chain = FakeChain(stake_rao=10**12, owners={hk: f"5Cold{hk}" for hk in hotkeys})
    receipt = _pass(obligations, journal, chain, config=_config(batch_size=2))
    assert [len(b["transfers"]) for b in receipt["batches"]] == [2, 2, 1]
    assert [s.nonce for s in chain.submitted] == [0, 1, 2]
    assert receipt["paid"]["transfers"] == 5


def test_obligations_not_due_yet_are_not_paid(journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = FakeChain(stake_rao=10**12, owners=OWNERS)
    early = _pass(obligations, journal, chain, now=NOW - 3600)
    assert early["due"]["obligations"] == 0 and not chain.submitted


# -- the journal and the receipts -----------------------------------------------------------------------------------------


def test_one_payer_at_a_time(tmp_path, journal):
    with pytest.raises(po.PayoutError):
        po.Journal(journal.path)


def test_the_journal_refuses_to_reserve_an_obligation_twice(journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    transfers, _, _ = po.plan_transfers([(o, "5ColdA") for o in obligations], available_rao=10**12,
                                        min_transfer_rao=0)
    by_id, cold = {o.obligation_id: o for o in obligations}, {o.obligation_id: "5ColdA" for o in obligations}
    journal.reserve("one", PASS_DAY, transfers, by_id, cold)
    with pytest.raises(po.PayoutError):
        journal.reserve("two", PASS_DAY, transfers, by_id, cold)
    assert [b["batch_id"] for b in journal.batches()] == ["one"]


def test_events_that_do_not_match_mark_a_paid_batch_and_stop_the_payer_for_a_person(journal):
    obligations = _ledger({PAID: {"5A": 0.01}, PAID + "-b": {"5B": 0.01}})
    chain = FakeChain(stake_rao=10**12, owners=OWNERS, on_submit="drop")
    _pass(obligations, journal, chain, wait_seconds=1.0, collector=(PAID,))
    (signed,) = chain.submitted
    chain.land(signed, events=[{"module": "System", "event": "ExtrinsicSuccess", "attributes": {}}])
    receipt = _pass(obligations, journal, chain, collector=(PAID, PAID + "-b"))
    assert receipt["recovered"][0]["state"] == po.BATCH_MISMATCH and "differ" in receipt["recovered"][0]["detail"]
    assert receipt["stopped"] and receipt["paid"]["transfers"] == 1 and len(chain.submitted) == 1
    paid_ids = [o.obligation_id for o in obligations if o.task_id == PAID]
    assert {journal.rows(paid_ids)[i]["state"] for i in paid_ids} == {ob.FINALIZED}
    # Paid, so it can only be settled as landed, once a person checked where the stake went.
    (batch,) = journal.needs_person()
    with pytest.raises(po.PayoutError):
        journal.settle_by_hand(batch["batch_id"], landed=False, evidence="looked")
    journal.settle_by_hand(batch["batch_id"], landed=True, evidence="block read: the stake went to 5ColdA")
    chain.on_submit = "include"
    resumed = _pass(obligations, journal, chain, collector=(PAID, PAID + "-b"))
    assert resumed["stopped"] is None and resumed["paid"]["transfers"] == 1


def test_reconciling_reads_mapped_and_listed_event_fields_and_their_subnets():
    def inclusion(netuid=81):
        return po.Inclusion(block_number=1, block_hash="0x1", success=True, events=(
            {"module": "SubtensorModule", "event": "StakeTransferred",
             "attributes": {"origin_coldkey": COLLECTOR, "destination_coldkey": "5ColdA", "hotkey": COLLECTOR_HOT,
                            "origin_netuid": 81, "destination_netuid": netuid}},
            {"module": "SubtensorModule", "event": "StakeTransferred",
             "attributes": [COLLECTOR, "5ColdB", COLLECTOR_HOT, 81, 81, 5]}))

    planned = [{"coldkey": "5ColdA"}, {"coldkey": "5ColdB"}]
    ok, _ = po.reconcile_events(planned, inclusion(), collector_coldkey=COLLECTOR, collector_hotkey=COLLECTOR_HOT,
                                netuid=81)
    assert ok
    wrong, why = po.reconcile_events(planned, inclusion(), collector_coldkey="5Other",
                                     collector_hotkey=COLLECTOR_HOT, netuid=81)
    assert not wrong and "not the collector's" in why
    elsewhere, why = po.reconcile_events(planned, inclusion(netuid=3), collector_coldkey=COLLECTOR,
                                         collector_hotkey=COLLECTOR_HOT, netuid=81)
    assert not elsewhere and "subnet 81" in why


def test_a_receipt_is_written_beside_earlier_ones_never_over_them(tmp_path, journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    receipt = _pass(obligations, journal, FakeChain(stake_rao=10**12, owners=OWNERS))
    first = po.write_receipt(receipt, tmp_path / "receipts")
    second = po.write_receipt(receipt, tmp_path / "receipts")
    assert first != second and json.loads(first.read_text())["schema"] == po.PAYOUT_RECEIPT_SCHEMA


@pytest.mark.parametrize("bad", [{"era_period": 63}, {"batch_size": 0}, {"batch_size": 29}, {"min_transfer_rao": -1},
                                 {"price_margin": -0.1}, {"price_margin": float("nan")}, {"min_transfer_rao": True},
                                 {"collector_hotkey": ""}])
def test_a_payout_config_out_of_range_is_refused(bad):
    with pytest.raises(ValueError):
        _config(**bad)


# -- the CLI ----------------------------------------------------------------------------------------------------------


def _registry_view(monkeypatch, rails=None, *, contract=(), retired=(), tasks=(PAID,)):
    from reliquary.ledger import sources

    async def read(**_):
        return sources.RegistryView(ceilings=_ceilings(*tasks), pay_ceilings={}, floored=[],
                                    collector_tasks=sorted(rails or {}), collector_from=dict(rails or {}),
                                    contract_tasks=tuple(contract), retired_tasks=tuple(retired))

    monkeypatch.setattr(sources, "read_registry_ceilings", read)


@pytest.mark.parametrize("contract", [False, True])
def test_ledger_pay_is_a_dry_run_by_default(tmp_path, monkeypatch, contract):
    from typer.testing import CliRunner

    from reliquary.ledger import cli

    _registry_view(monkeypatch)
    folder = tmp_path / "archives" / PAID
    folder.mkdir(parents=True)
    doc = {"task_id": PAID, "job_id": PAID, "work_period": WORK, "rewards_by_hotkey": {"5A": 0.01}, "cap": 0.5,
           "budget": 0.5, "max_price_per_token": 1e-8, "settled_at": cp.period_end(WORK) + 600}
    if contract:
        doc["pricing"] = "contract"
    (folder / f"{WORK:010d}-{WORK + 1:010d}.json").write_text(json.dumps(doc))
    chain = FakeChain(stake_rao=10**12, owners=OWNERS)

    class _Subtensor:
        async def close(self):
            return None

    async def fake_subtensor(network):
        return _Subtensor()

    monkeypatch.setattr(cli, "_subtensor", fake_subtensor)
    monkeypatch.setattr(cli, "_payout_chain", lambda subtensor, **kwargs: chain)
    journal = tmp_path / "journal.sqlite"
    args = ["pay", "--collector-coldkey", COLLECTOR, "--collector-hotkey", COLLECTOR_HOT, "--journal", str(journal),
            "--receipts", str(tmp_path / "receipts"), "--archives", str(tmp_path / "archives"),
            "--assume-collector", PAID, "--as-of", "2026-11-28T12:05:00"]
    result = CliRunner().invoke(cli.ledger_app, args)
    # No journal yet: the dry run plans, and says an execution would stop until one is initialised.
    assert result.exit_code == 3, result.output
    assert "DRY-RUN pass of 2026-11-28" in result.output
    # A contract order still running is held whole: its closing is not written yet.
    assert f"planned {0 if contract else 1} transfer(s)" in result.output
    assert f"contract closing missing {1 if contract else 0}" in result.output
    assert "not initialised" in result.output and "--confirm-plan" not in result.output
    assert not journal.exists() and chain.submitted == []
    (receipt,) = (tmp_path / "receipts").glob("payout-2026-11-28-dry-run-*.json")
    sources_used = json.loads(receipt.read_text())["sources"]
    assert sources_used["assumed_collector_tasks"] == [PAID] and sources_used["as_of_supplied"] is True
    handle = po.Journal(journal)
    handle.initialise(collector_coldkey=COLLECTOR, netuid=81, nonce=0, reason="a first journal")
    handle.close()
    ready = CliRunner().invoke(cli.ledger_app, args)
    assert ready.exit_code == 0, ready.output
    assert "retired contract orders" not in ready.output
    if not contract:
        assert "to pay this plan: --execute --confirm-rao" in ready.output and "--confirm-plan" in ready.output


def _pay_dry_run(tmp_path, monkeypatch, *, archives, rails, contract=(), retired=(), tasks=(PAID,)):
    """``ledger pay`` (a dry run with a journal) over a directory of archives; its receipt."""
    from typer.testing import CliRunner

    from reliquary.ledger import cli

    _registry_view(monkeypatch, rails=rails, contract=contract, retired=retired, tasks=tasks)
    chain = FakeChain(stake_rao=10**12, owners=OWNERS)

    class _Subtensor:
        async def close(self):
            return None

    async def fake_subtensor(network):
        return _Subtensor()

    monkeypatch.setattr(cli, "_subtensor", fake_subtensor)
    monkeypatch.setattr(cli, "_payout_chain", lambda subtensor, **kwargs: chain)
    journal = tmp_path / "journal.sqlite"
    handle = po.Journal(journal)
    handle.initialise(collector_coldkey=COLLECTOR, netuid=81, nonce=0, reason="a first journal")
    handle.close()
    result = CliRunner().invoke(cli.ledger_app, [
        "pay", "--collector-coldkey", COLLECTOR, "--collector-hotkey", COLLECTOR_HOT, "--journal", str(journal),
        "--receipts", str(tmp_path / "receipts"), "--archives", str(archives), "--as-of", "2026-11-28T12:05:00"])
    assert result.exit_code == 0, result.output
    (path,) = (tmp_path / "receipts").glob("payout-2026-11-28-dry-run-*.json")
    return {**json.loads(path.read_text()), "_output": result.output}


def _contract_archive(root, task, hotkey="5A"):
    (root / task).mkdir(parents=True)
    settled = cp.period_end(WORK) + 600
    doc = {"task_id": task, "job_id": task, "work_period": WORK, "rewards_by_hotkey": {hotkey: 0.01}, "cap": 0.5,
           "budget": 0.5, "max_price_per_token": 1e-8, "pricing": "contract", "settled_at": settled}
    (root / task / f"{WORK:010d}-{WORK + 1:010d}.json").write_text(json.dumps(doc))
    return doc, settled


@pytest.mark.parametrize("closing", ["absent", "malformed", "corrupt", "no time", "later", "valid"])
def test_ledger_pay_pays_a_retired_contract_order_only_on_a_valid_closing(tmp_path, monkeypatch, closing):
    from reliquary.infrastructure.corpus_closing_store import CLOSING_SCHEMA

    root = tmp_path / "archives"
    doc, settled = _contract_archive(root, PAID)
    closed = {"later": NOW + 1}.get(closing, settled + 3_000)  # NOW: the pass's --as-of
    if closing != "absent":
        (root / "closings").mkdir()
        document = {"schema": CLOSING_SCHEMA if closing != "malformed" else "another/v9", "task_id": PAID,
                    "closed_at": closed, "residual_debts_by_hotkey": {"5A": 0.002}}
        if closing == "no time":
            del document["closed_at"]
        body = json.dumps(document)
        path = root / "closings" / f"{PAID}.json"
        path.write_text(body[:20] if closing == "corrupt" else body)
        # A file's time proves nothing: the closing's is in its document.
        os.utime(path, (settled - 9_000, settled - 9_000))
    receipt = _pay_dry_run(tmp_path, monkeypatch, archives=root, rails={PAID: 0}, contract=(PAID,),
                           retired=(PAID,))
    gross = _ledger({PAID: {"5A": 0.01}})[0].amount_rao
    unreadable = closing in ("malformed", "corrupt", "no time")
    assert receipt["contract_closing_late"] == ([PAID] if closing in ("absent", "later") else [])
    assert receipt["held"][ob.CLOSING_UNREADABLE]["obligations"] == (1 if unreadable else 0)
    assert receipt["held"][ob.CLOSING_MISSING]["obligations"] == (1 if closing in ("absent", "later") else 0)
    if closing == "valid":
        ref = ob.ArchiveRef(task_id=PAID, work_period=WORK, entry_period=WORK + 1, document=doc, settled_at=settled)
        closings = {PAID: ob.Closing(task_id=PAID, closed_at=closed, residual={"5A": 0.002})}
        (net,) = ob.build_ledger([ref], ceilings=_ceilings(PAID), closings=closings, rails={PAID: 0}).obligations
        assert receipt["planned"]["transfers"] == 1
        assert net.offset_rao > 0 and receipt["planned"]["rao"] == net.amount_rao == gross - net.offset_rao
    else:
        # No valid closing read by the pass's time: nothing of the order is paid.
        assert receipt["planned"]["transfers"] == 0 and receipt["planned"]["rao"] == 0


def test_a_corrupt_closing_holds_its_own_order_and_no_other(tmp_path, monkeypatch):
    other = "order-gen-collector-b"
    root = tmp_path / "archives"
    _contract_archive(root, PAID)
    _, settled = _contract_archive(root, other, hotkey="5B")
    from reliquary.infrastructure.corpus_closing_store import CLOSING_SCHEMA

    (root / "closings").mkdir()
    (root / "closings" / f"{PAID}.json").write_text("{\"schema\": ")
    (root / "closings" / f"{other}.json").write_text(json.dumps({
        "schema": CLOSING_SCHEMA, "task_id": other, "closed_at": settled + 1, "residual_debts_by_hotkey": {}}))
    receipt = _pay_dry_run(tmp_path, monkeypatch, archives=root, rails={PAID: 0, other: 0},
                           contract=(PAID, other), tasks=(PAID, other))
    assert receipt["held"][ob.CLOSING_UNREADABLE]["obligations"] == 1
    assert "contract closing unreadable 1" in receipt["_output"]
    assert {t["coldkey"] for t in receipt["planned_transfers"]} == {OWNERS["5B"]}


def test_ledger_pay_reads_a_collector_rail_tasks_whole_history_past_the_window(tmp_path, monkeypatch):
    """What a collector-rail task still owes never leaves the payer's view: work older than --history-days is
    read, and an amount deferred under the floor waits and adds up with later work, however old. A native
    task's old work is not read (the weights paid it)."""
    from typer.testing import CliRunner

    from reliquary.ledger import cli

    _registry_view(monkeypatch, rails={PAID: 0})
    later = WORK + 20 * 20                                    # 20 days after WORK: due 2026-12-18 12:00 UTC
    for task, work in ((PAID, WORK), (PAID, later), (NATIVE, WORK)):
        folder = tmp_path / "archives" / task
        folder.mkdir(parents=True, exist_ok=True)
        doc = {"task_id": task, "job_id": task, "work_period": work, "rewards_by_hotkey": {"5A": 0.01},
               "cap": 0.5, "budget": 0.5, "max_price_per_token": 1e-8, "settled_at": cp.period_end(work) + 600}
        (folder / f"{work:010d}-{work + 1:010d}.json").write_text(json.dumps(doc))
    chain = FakeChain(stake_rao=10**12, owners=OWNERS)

    class _Subtensor:
        async def close(self):
            return None

    async def fake_subtensor(network):
        return _Subtensor()

    monkeypatch.setattr(cli, "_subtensor", fake_subtensor)
    monkeypatch.setattr(cli, "_payout_chain", lambda subtensor, **kwargs: chain)
    journal = tmp_path / "journal.sqlite"
    handle = po.Journal(journal)
    handle.initialise(collector_coldkey=COLLECTOR, netuid=81, nonce=0, reason="a first journal")
    handle.close()
    # The pass of 2026-12-20, 24 days after WORK, with the default 16 days of history: 1.476 alpha per
    # obligation, under a 2 alpha floor alone, over it together.
    args = ["pay", "--collector-coldkey", COLLECTOR, "--collector-hotkey", COLLECTOR_HOT, "--journal", str(journal),
            "--receipts", str(tmp_path / "receipts"), "--archives", str(tmp_path / "archives"),
            "--min-transfer", "2", "--as-of", "2026-12-20T12:05:00"]
    result = CliRunner().invoke(cli.ledger_app, args)
    assert result.exit_code == 0, result.output
    (path,) = (tmp_path / "receipts").glob("payout-2026-12-20-dry-run-*.json")
    receipt = json.loads(path.read_text())
    assert receipt["sources"]["history_days"] == 16 and receipt["sources"]["archives_read"] == 2
    assert receipt["due"]["obligations"] == 2 and receipt["deferred_below_minimum"]["obligations"] == 0
    (transfer,) = receipt["planned_transfers"]
    assert transfer["coldkey"] == "5ColdA" and len(transfer["obligation_ids"]) == 2
    assert transfer["amount_rao"] == 2 * 1_476_008_239
    # Alone, the old obligation waits under the floor; it is not dropped.
    (tmp_path / "archives" / PAID / f"{later:010d}-{later + 1:010d}.json").unlink()
    alone = CliRunner().invoke(cli.ledger_app, args)
    assert alone.exit_code == 0, alone.output
    (newest,) = set((tmp_path / "receipts").glob("payout-2026-12-20-dry-run-*.json")) - {path}
    deferred = json.loads(newest.read_text())
    assert deferred["deferred_below_minimum"]["obligations"] == 1 and deferred["planned"]["transfers"] == 0
    assert chain.submitted == []


def test_ledger_pay_executes_only_from_the_registry_with_a_wallet(tmp_path):
    from typer.testing import CliRunner

    from reliquary.ledger import cli

    base = ["pay", "--collector-coldkey", COLLECTOR, "--collector-hotkey", COLLECTOR_HOT, "--journal",
            str(tmp_path / "j.sqlite"), "--receipts", str(tmp_path / "r"), "--execute"]
    wallet = ["--wallet-name", "w"]
    # What an execution pays is pinned: no other source, no other time, no other terms.
    for extra in (["--prices", "none"] + wallet, ["--assume-collector", PAID] + wallet, [],
                  ["--archives", str(tmp_path)] + wallet, ["--as-of", "2026-11-28T12:05:00"] + wallet,
                  ["--pay-day", "2026-11-28"] + wallet, ["--lag-days", "2"] + wallet, ["--pay-at", "06:00"] + wallet,
                  ["--hold-hours", "1"] + wallet):
        result = CliRunner().invoke(cli.ledger_app, base + extra)
        assert result.exit_code != 0, extra
    assert not (tmp_path / "j.sqlite").exists()
    for gone in (["--rate", "chain"], ["--order-budget", f"{PAID}=1"]):
        assert CliRunner().invoke(cli.ledger_app, base[:-1] + gone).exit_code == 2


def test_events_are_normalized_to_ss58_accounts():
    from scalecodec.utils.ss58 import ss58_encode

    from reliquary.ledger.payout_chain import normalize_event, ss58

    key = "0x" + "11" * 32
    event = {"phase": {"ApplyExtrinsic": 1}, "extrinsic_idx": 1,
             "event": {"module_id": "SubtensorModule", "event_id": "StakeTransferred",
                       "attributes": (key, bytes.fromhex("22" * 32), "5Already", 81, 81, 10)}}
    normalized = normalize_event(event)
    assert normalized["module"] == "SubtensorModule" and normalized["event"] == "StakeTransferred"
    assert normalized["attributes"][:3] == [ss58_encode(key, ss58_format=42),
                                            ss58_encode(bytes.fromhex("22" * 32), ss58_format=42), "5Already"]
    assert ss58(81) == 81


# -- the owner's go, and transfers the chain refuses -------------------------------------------------------------------


def test_executing_pays_only_the_total_and_plan_a_confirmation_names(journal):
    obligations = _ledger({PAID: {"5A": 0.01, "5B": 0.02}})
    total = sum(o.amount_rao for o in obligations)
    chain = FakeChain(stake_rao=10**12, owners=OWNERS)
    digest = _pass(obligations, journal, chain, execute=False)["plan_digest"]
    for wrong_total, wrong_plan in ((None, digest), (total - 1, digest), (total + 1, digest), (total, None),
                                    (total, "0" * 16)):
        stopped = _pass(obligations, journal, chain, confirm=wrong_total, plan=wrong_plan)
        assert stopped["stopped"] and f"--confirm-rao {total} --confirm-plan {digest}" in stopped["stopped"]
        assert chain.submitted == [] and journal.batches() == []
    paid = _pass(obligations, journal, chain, confirm=total, plan=digest)
    assert paid["paid"]["rao"] == total and paid["confirmed_rao"] == total and paid["confirmed_plan"] == digest


def test_the_plan_digest_binds_destinations_amounts_and_obligations():
    one = [po.Transfer(coldkey="a", amount_rao=5, obligation_ids=("x", "y"))]
    assert po.plan_digest(one) == po.plan_digest([po.Transfer(coldkey="a", amount_rao=5, obligation_ids=("y", "x"))])
    for other in ([po.Transfer(coldkey="b", amount_rao=5, obligation_ids=("x", "y"))],
                  [po.Transfer(coldkey="a", amount_rao=6, obligation_ids=("x", "y"))],
                  [po.Transfer(coldkey="a", amount_rao=5, obligation_ids=("x",))]):
        assert po.plan_digest(other) != po.plan_digest(one)


def test_a_dry_run_shows_the_total_an_execution_will_ask_to_confirm(journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = FakeChain(stake_rao=10**12, owners=OWNERS, on_submit="drop")
    _pass(obligations, journal, chain, wait_seconds=1.0)
    chain.head += 200          # the dropped batch's window is over: it will be released
    preview = _pass(obligations, journal, chain, execute=False)
    assert preview["recovered"][0]["state"] == po.BATCH_EXPIRED
    assert preview["planned"]["rao"] == obligations[0].amount_rao and preview["in_flight_rao"] == 0
    chain.on_submit = "include"
    paid = _pass(obligations, journal, chain, confirm=preview["planned"]["rao"])
    assert paid["paid"]["rao"] == obligations[0].amount_rao


def test_a_refused_destination_is_retried_alone_then_held_for_a_person(journal):
    obligations = _ledger({PAID: {"5A": 0.01, "5B": 0.02}})
    chain = FakeChain(stake_rao=10**12, owners=OWNERS)
    chain.refuse = {"5ColdB"}
    first = _pass(obligations, journal, chain)
    assert first["batches"][0]["state"] == po.BATCH_FAILED and len(first["batches"][0]["transfers"]) == 2
    second = _pass(obligations, journal, chain)
    # Each transfer that failed goes alone: 5A is paid, 5B fails again by itself.
    assert sorted((len(b["transfers"]), b["state"]) for b in second["batches"]) == [
        (1, po.BATCH_FAILED), (1, po.BATCH_FINALIZED)]
    third = _pass(obligations, journal, chain)
    assert third["batches"][0]["state"] == po.BATCH_FAILED
    held = _pass(obligations, journal, chain)
    b_ids = [o.obligation_id for o in obligations if o.hotkey == "5B"]
    assert held["held"]["coldkey_refused"]["obligation_ids"] == b_ids and held["planned"]["transfers"] == 0
    # The coldkey is held, not only its old obligations: its new work is held too, and batches no one else.
    later = obligations + _ledger({PAID: {"5B": 0.01, "5C": 0.01}}, work=WORK + 20)
    next_day = _pass(later, journal, chain, now=NOW + 86_400, day=date(2026, 11, 29))
    assert next_day["held"]["coldkey_refused"]["obligations"] == 2
    assert [b["state"] for b in next_day["batches"]] == [po.BATCH_FINALIZED]
    assert [t["coldkey"] for t in next_day["batches"][0]["transfers"]] == ["5ColdC"]
    # A person fixes it (the swap announcement is gone) and clears it: paid once.
    chain.refuse = set()
    with pytest.raises(po.PayoutError):
        journal.clear_held(evidence="", coldkey="5ColdB")
    assert journal.clear_held(evidence="swap announcement withdrawn", coldkey="5ColdB") == 1
    paid = _pass(later, journal, chain, now=NOW + 86_400, day=date(2026, 11, 29))
    assert paid["paid"]["transfers"] == 1 and paid["paid"]["rao"] == sum(o.amount_rao for o in later
                                                                         if o.hotkey == "5B")
    assert set(_states(journal, later).values()) == {ob.RECONCILED}


def test_batches_put_retried_transfers_alone():
    transfers = [po.Transfer(coldkey=c, amount_rao=1, obligation_ids=(c,)) for c in ("a", "b", "c", "d")]
    assert [[t.coldkey for t in b] for b in po.batches_of(transfers, 2, alone={"b"})] == [["a", "c"], ["d"], ["b"]]


# -- receipts, published -------------------------------------------------------------------------------------------------


class _Bucket:
    """An S3 client over a dict, honouring IfNoneMatch and IfMatch; nothing else."""

    def __init__(self):
        self.objects: dict[str, tuple[bytes, str]] = {}
        self.puts = 0
        # What happens around a write, for a test: ``before_put(key, its conditions)`` runs before the write is
        # judged, ``after_put(key)`` once it is stored. ``after_get(key)`` runs once an object was found.
        self.before_put = self.after_put = self.after_get = None

    def __getattr__(self, name):
        raise AssertionError(f"the publisher called {name}")

    async def get_object(self, Bucket, Key):
        from botocore.exceptions import ClientError

        if Key not in self.objects:
            raise ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
        body, etag = self.objects[Key]
        if self.after_get is not None:
            self.after_get(Key)

        class _Body:
            async def read(self, *_):
                return body

        return {"Body": _Body(), "ETag": etag}

    async def put_object(self, Bucket, Key, Body, ContentType=None, IfNoneMatch=None, IfMatch=None):
        from botocore.exceptions import ClientError

        if self.before_put is not None:
            self.before_put(Key, {name: value for name, value in (("IfNoneMatch", IfNoneMatch), ("IfMatch", IfMatch))
                                  if value is not None})
        held = self.objects.get(Key)
        if (IfNoneMatch == "*" and held is not None) or (IfMatch is not None and (held is None or held[1] != IfMatch)):
            raise ClientError({"Error": {"Code": "PreconditionFailed"}}, "PutObject")
        self.puts += 1
        self.objects[Key] = (bytes(Body), f'"{self.puts}"')
        if self.after_put is not None:
            self.after_put(Key)


def _published(monkeypatch):
    from contextlib import asynccontextmanager

    from reliquary.infrastructure import storage

    bucket = _Bucket()

    @asynccontextmanager
    async def client(**_):
        yield bucket

    monkeypatch.setattr(storage, "get_s3_client", client)
    return bucket


def test_executed_receipts_are_published_once_with_an_index_and_dry_runs_never(tmp_path, monkeypatch, journal):
    from reliquary.ledger import receipts as rc

    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = FakeChain(stake_rao=10**12, owners=OWNERS)
    folder = tmp_path / "receipts"
    dry = po.write_receipt(_pass(obligations, journal, chain, execute=False), folder)
    paid = po.write_receipt(_pass(obligations, journal, chain), folder)
    bucket = _published(monkeypatch)
    plan = asyncio.run(rc.publish(folder.glob("*.json")))
    assert {r["path"]: r["action"] for r in plan} == {str(dry): "not_executed", str(paid): "would_write"}
    assert bucket.objects == {}
    done = asyncio.run(rc.publish(folder.glob("*.json"), execute=True))
    key = f"reliquary/public/payouts/transfers/2026-11-28/{paid.name}"
    assert [r["action"] for r in done if r["path"] == str(paid)] == ["written"]
    assert bucket.objects[key][0] == paid.read_bytes()
    index = json.loads(bucket.objects[rc.INDEX_KEY][0])
    assert [e["key"] for e in index["receipts"]] == [key] and index["receipts"][0]["rao"] == obligations[0].amount_rao
    again = asyncio.run(rc.publish(folder.glob("*.json"), execute=True))
    assert [r["action"] for r in again if r["path"] == str(paid)] == ["already_published"]
    assert len(json.loads(bucket.objects[rc.INDEX_KEY][0])["receipts"]) == 1
    paid.write_text(paid.read_text().replace('"pass_day"', '"pass_day" ', 1))
    with pytest.raises(rc.ReceiptError):
        asyncio.run(rc.publish([paid], execute=True))


def test_the_index_keeps_every_receipt_newest_first():
    from reliquary.ledger.receipts import merge_index

    old = {"key": "k1", "pass_day": "2026-11-28", "as_of": 1.0}
    new = {"key": "k2", "pass_day": "2026-11-29", "as_of": 2.0}
    merged = merge_index(merge_index(None, [old]), [new, old])
    assert [e["key"] for e in merged["receipts"]] == ["k2", "k1"]


def test_ledger_pay_keeps_its_journal_and_receipts_in_one_documented_place(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from reliquary.ledger import cli

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    _registry_view(monkeypatch)
    folder = tmp_path / "archives" / PAID
    folder.mkdir(parents=True)
    doc = {"task_id": PAID, "job_id": PAID, "work_period": WORK, "rewards_by_hotkey": {"5A": 0.01}, "cap": 0.5,
           "budget": 0.5, "max_price_per_token": 1e-8, "settled_at": cp.period_end(WORK) + 600}
    (folder / f"{WORK:010d}-{WORK + 1:010d}.json").write_text(json.dumps(doc))
    chain = FakeChain(stake_rao=10**12, owners=OWNERS)

    class _Subtensor:
        async def close(self):
            return None

    async def fake_subtensor(network):
        return _Subtensor()

    monkeypatch.setattr(cli, "_subtensor", fake_subtensor)
    monkeypatch.setattr(cli, "_payout_chain", lambda subtensor, **kwargs: chain)
    result = CliRunner().invoke(cli.ledger_app, [
        "pay", "--collector-coldkey", COLLECTOR, "--collector-hotkey", COLLECTOR_HOT,
        "--archives", str(tmp_path / "archives"), "--assume-collector", PAID, "--as-of", "2026-11-28T12:05:00"])
    assert result.exit_code == 3, result.output       # no journal yet
    assert str(tmp_path / "home/.reliquary/payout/journal.sqlite") in result.output
    assert list((tmp_path / "home/.reliquary/payout/receipts").glob("payout-2026-11-28-dry-run-*.json"))
    refused = CliRunner().invoke(cli.ledger_app, ["pay", "--collector-coldkey", COLLECTOR, "--collector-hotkey",
                                                  COLLECTOR_HOT, "--confirm-rao", "5"])
    assert refused.exit_code != 0


# -- one journal: a fresh, restored or second journal never pays again --------------------------------------------------


def test_an_execution_on_a_journal_never_initialised_sends_nothing(tmp_path):
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = FakeChain(stake_rao=10**12, owners=OWNERS)
    handle = po.Journal(tmp_path / "fresh.sqlite")
    receipt = _pass(obligations, handle, chain)
    handle.close()
    assert "not initialised" in receipt["stopped"] and chain.submitted == []
    assert receipt["planned"]["transfers"] == 1     # what it would have paid is shown, never sent


def test_a_restored_journal_stops_on_the_collectors_nonce_and_pays_nothing_twice(tmp_path, journal):
    import shutil

    obligations = _ledger({PAID: {"5A": 0.01, "5B": 0.02}})
    chain = FakeChain(stake_rao=10**12, owners=OWNERS)
    journal.db.execute("PRAGMA wal_checkpoint(FULL)")
    shutil.copy(journal.path, tmp_path / "backup.sqlite")          # yesterday's backup
    paid = _pass(obligations, journal, chain)
    assert paid["paid"]["transfers"] == 2
    journal.close()
    restored = po.Journal(tmp_path / "backup.sqlite")
    again = _pass(obligations, restored, chain)
    # The backup knows nothing of the batch sent since: it would plan the same obligations again. The
    # collector's nonce is past what it expects, so nothing is sent.
    assert again["planned"]["transfers"] == 2 and again["nonce"] == {"chain": 1, "journal": 0, "at_block": chain.head}
    assert "expects 0" in again["stopped"] and len(chain.submitted) == 1
    restored.close()


def test_an_extrinsic_signed_outside_the_payer_stops_it_until_a_person_resyncs(journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = FakeChain(stake_rao=10**12, owners=OWNERS)
    chain.foreign()                                   # the owner used the collector's key for something else
    stopped = _pass(obligations, journal, chain)
    assert stopped["stopped"] and "find-nonce" in stopped["stopped"] and chain.submitted == []
    with pytest.raises(po.PayoutError):
        journal.resync(nonce=1, reason="")
    assert journal.resync(nonce=1, reason="checked: one add_stake by the owner at nonce 0") == 0
    resumed = _pass(obligations, journal, chain)
    assert resumed["stopped"] is None and [s.nonce for s in chain.submitted] == [1]
    with pytest.raises(po.PayoutError):
        journal.resync(nonce=0, reason="going back")
    assert [d["kind"] for d in journal.decisions()] == ["initialise", "resync"]


def test_a_journal_kept_for_another_collector_or_subnet_stops_the_pass(tmp_path):
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = FakeChain(stake_rao=10**12, owners=OWNERS)
    handle = po.Journal(tmp_path / "other.sqlite")
    handle.initialise(collector_coldkey="5SomeoneElse", netuid=81, nonce=0, reason="test")
    receipt = _pass(obligations, handle, chain)
    handle.close()
    assert "belongs to collector 5SomeoneElse" in receipt["stopped"] and chain.submitted == []


def test_initialising_twice_is_refused_and_a_dry_run_never_writes_the_file(tmp_path, journal):
    with pytest.raises(po.PayoutError):
        journal.initialise(collector_coldkey=COLLECTOR, netuid=81, nonce=0, reason="again")
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = FakeChain(stake_rao=10**12, owners=OWNERS, on_submit="drop")
    _pass(obligations, journal, chain, wait_seconds=1.0)
    chain.head += 200
    # A dry run handed the writable journal settles the expired batch in a snapshot, not in the file.
    preview = _pass(obligations, journal, chain, execute=False)
    assert preview["recovered"][0]["state"] == po.BATCH_EXPIRED
    assert [b["state"] for b in journal.batches()] == [po.BATCH_SUBMITTED]


def test_journal_init_refuses_a_journal_that_does_not_hold_every_published_paid_batch(tmp_path, monkeypatch, journal):
    from reliquary.ledger import cli

    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = FakeChain(stake_rao=10**12, owners=OWNERS)
    receipt = _pass(obligations, journal, chain)
    po.write_receipt(receipt, tmp_path / "receipts")
    published = {b["extrinsic_hash"] for b in receipt["batches"]}

    class _Subtensor:
        async def close(self):
            return None

    async def fake_subtensor(network):
        return _Subtensor()

    monkeypatch.setattr(cli, "_subtensor", fake_subtensor)
    monkeypatch.setattr(cli, "_payout_chain", lambda subtensor, **kwargs: chain)

    def init(path, *, resync=False, published=published, receipts=tmp_path / "none"):
        return asyncio.run(cli.collect_journal_init(
            collector_coldkey=COLLECTOR, collector_hotkey=COLLECTOR_HOT, reason="disk lost", resync=resync,
            journal_path=path, receipts=receipts, network="test", netuid=81, published=published))

    # A new journal after paying: the published index (or a local receipt) lists a batch it does not hold.
    for kwargs in ({}, {"published": set(), "receipts": tmp_path / "receipts"}):
        with pytest.raises(typer_bad_parameter()):
            init(tmp_path / "new.sqlite", **kwargs)
    # The journal that paid holds them all: it can be re-aligned, and a first journal starts where nothing was paid.
    journal.close()
    assert "re-aligned" in init(journal.path, resync=True)
    assert "initialised at the collector's nonce 1" in init(tmp_path / "first.sqlite", published=set())


def typer_bad_parameter():
    import typer

    return typer.BadParameter


def test_a_pass_stops_while_an_earlier_paid_batch_is_not_published(journal):
    """journal-init can tell a journal that is not the one that paid only from the published index: a pass pays
    again only once every earlier paid batch is in it."""
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = FakeChain(stake_rao=10**12, owners=OWNERS)
    stopped = _pass(obligations, journal, chain, unpublished=["0xabc"])
    assert "not in the published index" in stopped["stopped"] and chain.submitted == []
    assert stopped["unpublished_paid_batches"] == ["0xabc"] and journal.batches() == []
    assert stopped["planned"]["transfers"] == 1       # what it would pay is still shown
    unchecked = _pass(obligations, journal, chain, execute=False)
    assert unchecked["unpublished_paid_batches"] is None and unchecked["stopped"] is None
    paid = _pass(obligations, journal, chain, unpublished=[])
    assert paid["stopped"] is None and paid["paid"]["transfers"] == 1


def test_ledger_pay_reads_the_published_index_against_its_executed_receipts(tmp_path, monkeypatch, journal):
    from unittest.mock import AsyncMock

    from reliquary.ledger import cli, receipts

    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = FakeChain(stake_rao=10**12, owners=OWNERS)
    receipt = _pass(obligations, journal, chain)
    po.write_receipt(receipt, tmp_path / "receipts")
    paid = {b["extrinsic_hash"] for b in receipt["batches"]}
    po.write_receipt(_pass(obligations, journal, chain, execute=False), tmp_path / "receipts")   # a dry run: ignored

    def unpublished(published, *, strict):
        monkeypatch.setattr(receipts, "published_batches", AsyncMock(return_value=published))
        return asyncio.run(cli.unpublished_paid_batches(tmp_path / "receipts", strict=strict))

    assert unpublished(set(), strict=True) == sorted(paid)
    assert unpublished(paid, strict=True) == []
    monkeypatch.setattr(receipts, "published_batches", AsyncMock(side_effect=RuntimeError("no bucket")))
    with pytest.raises(RuntimeError):
        asyncio.run(cli.unpublished_paid_batches(tmp_path / "receipts", strict=True))
    assert asyncio.run(cli.unpublished_paid_batches(tmp_path / "receipts", strict=False)) is None
    # No executed receipt that paid: nothing to check, the bucket is not read.
    monkeypatch.setattr(receipts, "published_batches", AsyncMock(side_effect=AssertionError("not read")))
    assert asyncio.run(cli.unpublished_paid_batches(tmp_path / "none", strict=True)) == []

    # Through the command: a dry run beside that unpublished receipt says the execution would stop.
    from typer.testing import CliRunner

    _registry_view(monkeypatch, rails={PAID: 0})
    folder = tmp_path / "archives" / PAID
    folder.mkdir(parents=True)
    doc = {"task_id": PAID, "job_id": PAID, "work_period": WORK, "rewards_by_hotkey": {"5B": 0.01}, "cap": 0.5,
           "budget": 0.5, "max_price_per_token": 1e-8, "settled_at": cp.period_end(WORK) + 600}
    (folder / f"{WORK:010d}-{WORK + 1:010d}.json").write_text(json.dumps(doc))
    monkeypatch.setattr(cli, "_subtensor", AsyncMock(return_value=SimpleNamespace(close=AsyncMock())))
    monkeypatch.setattr(cli, "_payout_chain", lambda subtensor, **kwargs: chain)
    monkeypatch.setattr(receipts, "published_batches", AsyncMock(return_value=set()))
    journal.close()
    args = ["pay", "--collector-coldkey", COLLECTOR, "--collector-hotkey", COLLECTOR_HOT, "--journal",
            str(journal.path), "--receipts", str(tmp_path / "receipts"), "--archives", str(tmp_path / "archives"),
            "--as-of", "2026-11-28T12:05:00"]
    held = CliRunner().invoke(cli.ledger_app, args)
    assert held.exit_code == 3 and "not in the published index" in held.output, held.output
    read = AsyncMock(return_value=paid)
    monkeypatch.setattr(receipts, "published_batches", read)
    ready = CliRunner().invoke(cli.ledger_app, args)
    assert ready.exit_code == 0 and "--confirm-plan" in ready.output, ready.output
    # The index is read in the bucket the receipts are published to, when one is named.
    assert read.await_args.kwargs == {"bucket": None}
    assert CliRunner().invoke(cli.ledger_app, args + ["--bucket", "payouts-public"]).exit_code == 0
    assert read.await_args.kwargs == {"bucket": "payouts-public"}


# -- an outcome the chain does not tell, or a read that cannot be right, is never settled as unpaid ----------------------


def test_an_included_batch_whose_outcome_is_unreadable_is_held_for_a_person_never_repaid(journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = FakeChain(stake_rao=10**12, owners=OWNERS, on_submit="drop")
    _pass(obligations, journal, chain, wait_seconds=1.0)
    (signed,) = chain.submitted
    # Included, but its events came back empty (a node error decodes as no events): it may have paid.
    chain.land(signed, events=[], outcome=None)
    receipt = _pass(obligations, journal, chain)
    assert receipt["recovered"][0]["state"] == po.BATCH_UNKNOWN and receipt["stopped"]
    assert set(_states(journal, obligations).values()) == {ob.SUBMITTED} and len(chain.submitted) == 1
    assert receipt["planned"]["transfers"] == 0
    (batch,) = journal.needs_person()
    journal.settle_by_hand(batch["batch_id"], landed=True, evidence="block read: StakeTransferred to 5ColdA")
    assert set(_states(journal, obligations).values()) == {ob.FINALIZED}
    assert _pass(obligations, journal, chain)["planned"]["transfers"] == 0


def test_a_failed_outcome_with_stake_moved_is_unknown_not_failed(journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = FakeChain(stake_rao=10**12, owners=OWNERS, on_submit="drop")
    _pass(obligations, journal, chain, wait_seconds=1.0)
    (signed,) = chain.submitted
    chain.land(signed, success=False, events=[
        {"module": "SubtensorModule", "event": "StakeTransferred",
         "attributes": [COLLECTOR, "5ColdA", COLLECTOR_HOT, 81, 81, 1]},
        {"module": "System", "event": "ExtrinsicFailed", "attributes": {}}])
    receipt = _pass(obligations, journal, chain)
    assert receipt["recovered"][0]["state"] == po.BATCH_UNKNOWN and len(chain.submitted) == 1


def test_a_nonce_read_below_the_batch_settles_nothing(journal):
    obligations = _ledger({PAID: {"5A": 0.01, "5B": 0.01}})
    chain = FakeChain(stake_rao=10**12, owners=OWNERS)
    _pass(obligations[:1], journal, chain, collector=(PAID,))
    chain.on_submit = "drop"
    second = _pass(obligations, journal, chain, wait_seconds=1.0)
    assert second["batches"][0]["state"] == po.BATCH_PENDING and second["batches"][0]["nonce"] == 1
    chain.head += 200                       # past its window: a nonce read of 0 would call it expired
    chain.bad_nonce_reads = 1               # one read comes back as the empty default
    receipt = _pass(obligations, journal, chain, confirm=None, plan=None)
    assert receipt["recovered"][0]["state"] == po.BATCH_UNREADABLE and "could not be read" in receipt["stopped"]
    assert [b["state"] for b in journal.batches()][-1] == po.BATCH_SUBMITTED and len(chain.submitted) == 2


def test_an_unfetchable_block_settles_nothing(journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = FakeChain(stake_rao=10**12, owners=OWNERS, on_submit="drop")
    _pass(obligations, journal, chain, wait_seconds=1.0)
    chain.foreign()
    chain.unreadable_blocks = True
    receipt = _pass(obligations, journal, chain)
    assert receipt["recovered"][0]["state"] == po.BATCH_UNREADABLE and receipt["stopped"]
    assert [b["state"] for b in journal.batches()] == [po.BATCH_SUBMITTED]


def test_attempts_count_only_failures_on_chain(journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = FakeChain(stake_rao=10**12, owners=OWNERS)

    class Aborts(FakeSigner):
        async def sign(self, transfers, **kwargs):
            raise KeyboardInterrupt("the owner cancelled the password prompt")

    for _ in range(po.MAX_ATTEMPTS + 1):
        with pytest.raises(KeyboardInterrupt):
            _pass(obligations, journal, chain, signer=Aborts())
    paid = _pass(obligations, journal, chain)
    assert paid["paid"]["transfers"] == 1 and paid["held"]["coldkey_refused"]["obligations"] == 0
    assert journal.rows([obligations[0].obligation_id])[obligations[0].obligation_id]["attempts"] == 0


# -- RL orders on the collector rail ----------------------------------------------------------------------------------

RL = "order-rl-collector"


def _rl_refs(rewards, *, task=RL, work=WORK, pricing="auction", price=1e-8):
    """An RL ledger archive of a collector-rail order (``rl_ledger.settle``), at its order's price."""
    doc = {"schema": ob.RL_ARCHIVE_SCHEMA, "task_id": task, "mechanism": ob.RL_MECHANISM, "work_period": work,
           "entry_period": work + 1, "rewards_by_hotkey": rewards, "cap": 0.5, "groups": 4,
           "matched_tokens": 10**5, "max_price_per_token": price, "pricing": pricing, "payout_rail": "collector"}
    return [ob.ArchiveRef(task_id=task, work_period=work, entry_period=work + 1, document=doc,
                          settled_at=cp.period_end(work) + 900)]


def _corpus_and_rl(rl_pricing="auction"):
    corpus = _ledger({PAID: {"5A": 0.01}})
    auction = ob.Ceiling(miner_alpha_per_period=E, max_price_pool_share_per_token=1e-8, pricing=ob.PRICING_AUCTION)
    rl = ob.build_ledger(_rl_refs({"5B": 0.02, "5C": 0.004}, pricing=rl_pricing), ceilings={RL: [auction]})
    assert rl.anomalies == ()
    return list(corpus), list(rl.obligations)


def test_a_pass_with_a_corpus_and_an_rl_collector_order_plans_both(journal):
    corpus, rl = _corpus_and_rl()
    assert {o.unit_type for o in rl} == {ob.UNIT_RL_ROLLOUTS}
    chain = FakeChain(stake_rao=10**12, owners=OWNERS)
    receipt = _pass(corpus + rl, journal, chain, collector=(PAID, RL))
    paid = {oid for b in receipt["batches"] for t in b["transfers"] for oid in t["obligation_ids"]}
    assert paid == {o.obligation_id for o in corpus + rl}
    assert receipt["paid"]["rao"] == ob.amount_rao(0.01, E) + ob.amount_rao(0.02, E) + ob.amount_rao(0.004, E)
    assert {row["task_id"] for row in receipt["valued_under"]} == {PAID, RL}
    assert set(_states(journal, corpus + rl).values()) == {ob.RECONCILED}


def test_a_contract_priced_rl_order_is_held_beside_a_paid_corpus_order(journal):
    corpus, rl = _corpus_and_rl("contract")
    chain = FakeChain(stake_rao=10**12, owners=OWNERS)
    # Held whole until its closing is read (#683), as a corpus contract order is.
    receipt = _pass(corpus + rl, journal, chain, collector=(PAID, RL), contract_holds={RL: ob.CLOSING_MISSING})
    assert sorted(receipt["held"][ob.CLOSING_MISSING]["obligation_ids"]) == sorted(o.obligation_id for o in rl)
    assert list(_states(journal, corpus + rl)) == [corpus[0].obligation_id]


@pytest.mark.parametrize("rl_pricing", ["auction", "contract"])
def test_ledger_pay_values_an_rl_collector_order_from_the_registry_beside_a_corpus_one(tmp_path, monkeypatch,
                                                                                        rl_pricing):
    """The registry's RL training order (auction-priced, its ceiling frozen in its params) on the collector rail:
    the pass plans its archive at that ceiling's rate with the corpus order's; under contract, it is held."""
    from typer.testing import CliRunner

    from reliquary.ledger import cli, sources

    def params(**extra):
        return {"settlement": cp.SETTLEMENT_PERIOD_EMA, "cap": 0.5, "max_price_per_token": 1e-8,
                "max_price_alpha_per_mtoken": 1e-8 * 1e6 * E, "max_price_miner_alpha_per_period": E,
                "max_price_set_at": 1_795_000_000.0, "payout_rail": "collector", "payout_rail_from": WORK, **extra}
    declared = {PAID: SimpleNamespace(params=params(pricing="auction")),
                RL: SimpleNamespace(params=params(pricing=rl_pricing))}

    async def read(**_):
        return sources.registry_ceilings(declared)
    monkeypatch.setattr(sources, "read_registry_ceilings", read)
    archives = tmp_path / "archives"
    corpus = {"task_id": PAID, "job_id": PAID, "work_period": WORK, "rewards_by_hotkey": {"5A": 0.01}, "cap": 0.5,
              "budget": 0.5, "max_price_per_token": 1e-8, "payout_rail": "collector",
              "settled_at": cp.period_end(WORK) + 600}
    (rl_ref,) = _rl_refs({"5B": 0.02}, pricing=rl_pricing)
    for task, doc in ((PAID, corpus), (RL, {**rl_ref.document, "settled_at": cp.period_end(WORK) + 900})):
        (archives / task).mkdir(parents=True)
        (archives / task / f"{WORK:010d}-{WORK + 1:010d}.json").write_text(json.dumps(doc))
    chain = FakeChain(stake_rao=10**12, owners=OWNERS)

    class _Subtensor:
        async def close(self):
            return None

    async def fake_subtensor(network):
        return _Subtensor()

    monkeypatch.setattr(cli, "_subtensor", fake_subtensor)
    monkeypatch.setattr(cli, "_payout_chain", lambda subtensor, **kwargs: chain)
    journal = tmp_path / "journal.sqlite"
    handle = po.Journal(journal)
    handle.initialise(collector_coldkey=COLLECTOR, netuid=81, nonce=0, reason="a first journal")
    handle.close()
    args = ["pay", "--collector-coldkey", COLLECTOR, "--collector-hotkey", COLLECTOR_HOT, "--journal", str(journal),
            "--receipts", str(tmp_path / "receipts"), "--archives", str(archives), "--as-of", "2026-11-28T12:05:00"]
    result = CliRunner().invoke(cli.ledger_app, args)
    assert result.exit_code == 0, result.output
    (path,) = (tmp_path / "receipts").glob("payout-2026-11-28-dry-run-*.json")
    receipt = json.loads(path.read_text())
    assert receipt["sources"]["collector_rails"] == {PAID: WORK, RL: WORK}
    assert receipt["sources"]["ledger_anomalies"] == 0
    planned = {t["coldkey"]: t["amount_rao"] for t in receipt["planned_transfers"]}
    if rl_pricing == "contract":
        assert planned == {"5ColdA": ob.amount_rao(0.01, E)}
        assert receipt["held"][ob.CLOSING_MISSING]["obligations"] == 1          # until its closing (#683)
    else:
        assert planned == {"5ColdA": ob.amount_rao(0.01, E), "5ColdB": ob.amount_rao(0.02, E)}
        (rl_row,) = [row for row in receipt["valued_under"] if row["task_id"] == RL]
        assert rl_row["rate_source"] == ob.RATE_FROZEN and rl_row["price_ceiling"]["pricing"] == ob.PRICING_AUCTION
    assert chain.submitted == []


# -- what is held, and what is not the collector's to pay -----------------------------------------------------------------


def test_only_frozen_rates_are_paid_and_the_amount_first_sent_is_kept(journal):
    frozen = _ledger({PAID: {"5A": 0.01}})
    chain = FakeChain(stake_rao=10**12, owners=OWNERS, on_submit="fail")
    assert _pass(frozen, journal, chain)["batches"][0]["state"] == po.BATCH_FAILED
    # The next day the same obligation is valued otherwise (another rate): it is held, never sent recomputed.
    from dataclasses import replace

    revalued = [replace(o, amount_rao=o.amount_rao * 2) for o in frozen]
    chain.on_submit = "include"
    held = _pass(revalued, journal, chain)
    assert held["held"]["amount_changed"]["obligation_ids"] == [frozen[0].obligation_id]
    assert held["planned"]["transfers"] == 0 and len(chain.submitted) == 1
    chained = [replace(o, rate_source=ob.RATE_CHAIN) for o in _ledger({PAID: {"5B": 0.01}})]
    receipt = _pass(chained, journal, chain)
    assert receipt["held"]["rate_not_frozen"]["obligations"] == 1 and receipt["planned"]["transfers"] == 0


def test_work_before_the_rails_first_period_is_the_weights_to_pay(journal):
    before = _ledger({PAID: {"5A": 0.01}}, work=WORK - 1)
    after = _ledger({PAID: {"5B": 0.01}})
    chain = FakeChain(stake_rao=10**12, owners=OWNERS)
    receipt = _pass(before + after, journal, chain, collector={PAID: WORK})
    paid = {oid for b in receipt["batches"] for t in b["transfers"] for oid in t["obligation_ids"]}
    assert paid == {after[0].obligation_id} and receipt["native_rail"]["obligations"] == 1


def test_a_collector_that_is_the_owners_or_does_not_hold_its_hotkey_pays_nothing(journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    for subnet, holder in (((COLLECTOR, "5OwnerHot"), COLLECTOR), (("5Owner", COLLECTOR_HOT), COLLECTOR),
                           (("5Owner", "5OwnerHot"), "5SomeoneElse")):
        chain = FakeChain(stake_rao=10**12, owners={**OWNERS, COLLECTOR_HOT: holder})
        chain.owners[COLLECTOR_HOT] = holder
        chain.subnet = subnet
        receipt = _pass(obligations, journal, chain)
        assert receipt["stopped"] and chain.submitted == [], subnet


def test_an_obligation_owed_to_the_subnet_owners_coldkey_is_held(journal):
    obligations = _ledger({PAID: {"5A": 0.01, "5B": 0.01}})
    chain = FakeChain(stake_rao=10**12, owners={**OWNERS, "5B": "5Owner"})
    receipt = _pass(obligations, journal, chain)
    assert receipt["held"]["to_subnet_owner"]["obligations"] == 1
    assert [t["coldkey"] for b in receipt["batches"] for t in b["transfers"]] == ["5ColdA"]


def test_a_due_journal_row_whose_archive_is_gone_is_reported(journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = FakeChain(stake_rao=10**12, owners=OWNERS, on_submit="fail")
    _pass(obligations, journal, chain)
    receipt = _pass([], journal, chain)
    assert receipt["journal_only"]["obligation_ids"] == [obligations[0].obligation_id]
    assert receipt["journal_only"]["rao"] == obligations[0].amount_rao


# -- receipts from the journal ------------------------------------------------------------------------------------------


def test_every_settled_batch_goes_in_a_receipt_once_even_after_a_crash(tmp_path, journal):
    obligations = _ledger({PAID: {"5A": 0.01, "5B": 0.02}})
    chain = FakeChain(stake_rao=10**12, owners=OWNERS)
    first = _pass(obligations, journal, chain, receipted=False)
    # The pass "crashed" before its receipt was written: the next one lists the batch, until one is written.
    second = _pass(obligations, journal, chain, receipted=False)
    assert [b["batch_id"] for b in second["unreported"]] == [first["batches"][0]["batch_id"]]
    assert second["paid"]["transfers"] == 2 and second["reported_batch_ids"] == [first["batches"][0]["batch_id"]]
    journal.mark_receipted(second["reported_batch_ids"])
    third = _pass(obligations, journal, chain)
    assert third["unreported"] == [] and third["paid"]["transfers"] == 0
    # A pass that raises leaves a receipt marked incomplete with what the journal settled.
    partial = po.incomplete_receipt(journal, config=_config(), pass_day=PASS_DAY, now=NOW, execute=True,
                                    error=RuntimeError("read timed out"))
    assert partial["incomplete"] and partial["unreported"] == [] and "read timed out" in partial["stopped"]


def test_fees_are_reported_in_tao(journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    receipt = _pass(obligations, journal, FakeChain(stake_rao=10**12, owners=OWNERS))
    assert receipt["batches"][0]["fee_tao_rao"] == 125_000
    assert receipt["paid"]["fee_tao_rao"] == 125_000 and receipt["paid"]["fee_tao"] == 125_000 / 10**9


def test_an_execution_stopped_before_sending_is_not_published(tmp_path, monkeypatch, journal):
    from reliquary.ledger import receipts as rc

    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = FakeChain(stake_rao=10**12, owners=OWNERS)
    stopped = po.write_receipt(_pass(obligations, journal, chain, confirm=1), tmp_path / "r")
    _published(monkeypatch)
    assert [r["action"] for r in asyncio.run(rc.publish([stopped]))] == ["no_batch"]


def test_the_index_lists_every_paid_batch_hash(tmp_path, monkeypatch, journal):
    from reliquary.ledger import receipts as rc

    obligations = _ledger({PAID: {"5A": 0.01}})
    receipt = _pass(obligations, journal, FakeChain(stake_rao=10**12, owners=OWNERS))
    path = po.write_receipt(receipt, tmp_path / "r")
    bucket = _published(monkeypatch)
    asyncio.run(rc.publish([path], execute=True))
    assert asyncio.run(rc.published_batches()) == {receipt["batches"][0]["extrinsic_hash"].lower()}
    assert rc.local_paid_hashes(tmp_path / "r") == {receipt["batches"][0]["extrinsic_hash"].lower()}
    assert json.loads(bucket.objects[rc.INDEX_KEY][0])["receipts"][0]["paid_batches"]


# -- the person's commands ------------------------------------------------------------------------------------------------


def test_settle_needs_an_explicit_landed_or_not_and_evidence(tmp_path, journal):
    from typer.testing import CliRunner

    from reliquary.ledger import cli

    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = FakeChain(stake_rao=10**12, owners=OWNERS, on_submit="drop")
    _pass(obligations, journal, chain, wait_seconds=1.0)
    chain.foreign()
    _pass(obligations, journal, chain)
    (batch,) = journal.needs_person()
    journal.close()
    base = ["settle", batch["batch_id"], "--journal", str(journal.path)]
    assert CliRunner().invoke(cli.ledger_app, base + ["--evidence", "read"]).exit_code != 0
    assert CliRunner().invoke(cli.ledger_app, base + ["--not-landed"]).exit_code != 0
    done = CliRunner().invoke(cli.ledger_app, base + ["--not-landed", "--evidence", "block 21004: an add_stake"])
    assert done.exit_code == 0, done.output
    reopened = po.Journal(journal.path)
    assert reopened.batch(batch["batch_id"])["state"] == po.BATCH_VOID
    assert reopened.decisions()[-1]["evidence"] == "block 21004: an add_stake"
    reopened.close()
    cleared = CliRunner().invoke(cli.ledger_app, ["clear-held", "--coldkey", "5ColdA", "--evidence", "fixed",
                                                  "--journal", str(journal.path)])
    assert cleared.exit_code == 0 and "0 obligation(s) cleared" in cleared.output


# -- the floor: the chain's minimum stake at the subnet's price, never below its transfer minimum -------------------------


def _owed(alpha):
    """The share of a period that owes ``alpha`` at the frozen rate E."""
    return alpha / E


def test_the_default_floor_is_the_chain_minimum_stake_at_the_subnet_price(journal):
    obligations = _ledger({PAID: {"5A": _owed(0.4), "5B": _owed(0.6)}})
    chain = FakeChain(stake_rao=10**12, owners=OWNERS)
    receipt = _pass(obligations, journal, chain, config=_config(min_transfer_rao=None))
    # 0.002 TAO at 0.005 TAO per alpha is 0.4 alpha; +25 % for the price to move: 0.5 alpha.
    assert receipt["min_transfer_rao"] == 500_000_000 and receipt["min_transfer_tao"] == pytest.approx(0.0025)
    assert receipt["alpha_price_rao"] == 5_000_000 and receipt["alpha_price_tao"] == 0.005
    assert "DefaultMinStake" in receipt["min_transfer_source"] and "current_alpha_price" in receipt["alpha_price_source"]
    assert receipt["chain_transfer_minimum_rao"] == 25_000_000          # 0.0001 TAO, +25 %
    assert [t["coldkey"] for b in receipt["batches"] for t in b["transfers"]] == ["5ColdB"]
    assert receipt["deferred_below_minimum"]["obligations"] == 1 and receipt["min_transfer_given_rao"] is None
    # The price doubles: the same 0.4 alpha is now worth enough.
    chain.price_rao = 10_000_000
    later = _pass(obligations, journal, chain, config=_config(min_transfer_rao=None))
    assert later["min_transfer_rao"] == 250_000_000 and later["paid"]["transfers"] == 1


def test_no_floor_given_goes_below_the_chains_transfer_minimum(journal):
    obligations = _ledger({PAID: {"5A": _owed(0.02), "5B": _owed(0.03)}})
    chain = FakeChain(stake_rao=10**12, owners=OWNERS)
    receipt = _pass(obligations, journal, chain, config=_config(min_transfer_rao=0))
    # 0.02 alpha is worth exactly 0.0001 TAO: under the chain's minimum once the margin is counted, never sent.
    assert receipt["min_transfer_rao"] == 25_000_000 and "raised to the chain's transfer minimum" in \
        receipt["min_transfer_source"]
    assert [t["coldkey"] for b in receipt["batches"] for t in b["transfers"]] == ["5ColdB"]
    assert po.transfer_floor(10**9, 5_000_000, 0.25)["alpha_rao"] == 10**9          # a higher floor is kept


def test_the_floor_is_exact_and_a_price_that_cannot_be_read_stops_the_pass(journal):
    assert po.alpha_worth(2_000_000, 3, 0.25) == -(-2_000_000 * 5 * 10**9 // (4 * 3))       # rounded up, exact
    for bad in (0, -1, None, 1.5):
        with pytest.raises(po.ChainReadError):
            po.alpha_worth(2_000_000, bad, 0.25)
    chain = FakeChain(stake_rao=10**12, owners=OWNERS)
    chain.price_rao = 0
    with pytest.raises(po.ChainReadError):
        _pass(_ledger({PAID: {"5A": 0.01}}), journal, chain)
    assert chain.submitted == []


# -- batches: at most 16 by default, cut to the runtime's weight; a pool refusal is never sent -----------------------------


def test_batches_are_cut_to_the_runtimes_per_extrinsic_weight(journal):
    hotkeys = {f"5H{i:02d}": 0.001 * (i + 1) for i in range(20)}
    obligations = _ledger({PAID: hotkeys})
    chain = FakeChain(stake_rao=10**13, owners={hk: f"5Cold{hk}" for hk in hotkeys})
    chain.max_weight = (1_000, None)            # 100 per transfer: nine fit under 90 % of the limit
    signer = FakeSigner()
    receipt = _pass(obligations, journal, chain, signer=signer)
    assert [len(b["transfers"]) for b in receipt["batches"]] == [9, 9, 2]
    assert [b["declared_weight"] for b in receipt["batches"]] == [[900, None], [900, None], [200, None]]
    assert signer.weighed == [16, 9, 11, 9, 2] and receipt["paid"]["transfers"] == 20
    assert receipt["max_extrinsic_weight"] == [1_000, None] and [s.nonce for s in chain.submitted] == [0, 1, 2]


def test_a_batch_size_above_the_runtimes_cap_is_refused():
    assert po.DEFAULT_BATCH_SIZE == 16 and po.MAX_BATCH_SIZE == 28
    _config(batch_size=28)
    with pytest.raises(ValueError):
        _config(batch_size=29)


def test_a_batch_the_nodes_pool_refuses_was_never_sent(journal):
    obligations = _ledger({PAID: {"5A": 0.01, "5B": 0.02}})
    chain = FakeChain(stake_rao=10**12, owners=OWNERS, on_submit="reject")
    head = chain.head
    receipt = _pass(obligations, journal, chain, wait_seconds=600.0)
    (batch,) = receipt["batches"]
    # Released at once: no waiting out the window, no attempt counted, nothing more sent this pass.
    assert batch["state"] == po.BATCH_EXPIRED and "refused by the node's transaction pool" in batch["detail"]
    assert chain.head == head and "due again" in receipt["stopped"]
    rows = journal.rows(o.obligation_id for o in obligations)
    assert {r["state"] for r in rows.values()} == {ob.DUE} and {r["attempts"] for r in rows.values()} == {0}
    chain.on_submit = "include"
    paid = _pass(obligations, journal, chain)
    assert paid["paid"]["transfers"] == 2 and [s.nonce for s in chain.submitted] == [0, 0]


BAD_PROOF = "Invalid Transaction: Transaction has a bad signature"


def _node_behind(chain, blocks):
    """``chain`` sent to through a node whose head is ``blocks`` behind the finalized one the pass reads. It takes an
    extrinsic for its next block: one whose era begins past its head, or is over by that block, has no valid
    signature there."""
    submit = chain.submit

    async def judged(signed):
        at = chain.head - blocks
        if not signed.era_block <= at or at + 1 >= signed.era_block + signed.era_period:
            chain.submitted.append(signed)
            raise po.PoolRejected(BAD_PROOF)
        await submit(signed)

    chain.submit = judged


@pytest.mark.parametrize("period, lag", [(4, 0), (8, 1), (16, 2), (32, 4), (64, 8), (128, 8), (256, 8)])
def test_an_era_begins_a_few_blocks_before_the_head_and_is_never_half_spent(period, lag):
    config = _config(era_period=period)
    assert config.birth_block(21_000) == 21_000 - lag and lag <= po.BIRTH_LAG_BLOCKS
    # Seven eighths of it are left at the head, and it never begins before the first block.
    assert 8 * (config.birth_block(21_000) + period - 21_000) >= 7 * period
    assert config.birth_block(1) == config.birth_block(2 if lag else 1) == 1


@pytest.mark.parametrize("behind", [0, 1, po.BIRTH_LAG_BLOCKS, po.BIRTH_LAG_BLOCKS + 1])
def test_a_batch_is_taken_by_a_node_a_few_blocks_behind_the_head_it_was_signed_on(journal, behind):
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain, signer, eras = FakeChain(stake_rao=10**12, owners=OWNERS), FakeSigner(), []
    chain.max_weight, declared, head = (10**12, None), signer.declared_weight, chain.head
    nonces, payer_nonce = [], chain.payer_nonce

    async def declared_weight(transfers, **at):
        eras.append(at["era_block"])
        return await declared(transfers, **at)

    async def read_nonce(block):
        nonces.append(block)
        return await payer_nonce(block)

    signer.declared_weight, chain.payer_nonce = declared_weight, read_nonce
    _node_behind(chain, behind)
    receipt = _pass(obligations, journal, chain, signer=signer)
    (batch,), (signed,) = receipt["batches"], chain.submitted
    # Weighed and signed with the same era; the nonce stays read at the head.
    assert eras == [signed.era_block] == [batch["era_block"]] == [head - po.BIRTH_LAG_BLOCKS]
    assert head in nonces and min(nonces) == head
    if behind <= po.BIRTH_LAG_BLOCKS:
        assert batch["state"] == po.BATCH_FINALIZED and receipt["stopped"] is None
    else:
        assert batch["state"] == po.BATCH_EXPIRED and batch["refused_by_pool"]
        # The node's reason is in the receipt, where the batch and the stop say what happened.
        assert batch["detail"] == f"refused by the node's transaction pool, never sent: {BAD_PROOF}"
        assert BAD_PROOF in receipt["stopped"] and BAD_PROOF in journal.batch(batch["batch_id"])["detail"]


@pytest.mark.parametrize("period", [4, 8, 64])
def test_an_extrinsic_is_found_anywhere_in_its_era_and_expires_only_past_it(period):
    tip, digest = 21_000, "0x" + "ab" * 32
    birth = _config(era_period=period).birth_block(tip)
    batch = {"nonce": 0, "era_block": birth, "era_period": period, "extrinsic_hash": digest}

    def located(*, head, nonce, at=None):
        chain = FakeChain(stake_rao=0, owners={}, head=head)
        chain.nonce = nonce
        if at is not None:
            chain.blocks[at] = [(digest, po.Inclusion(block_number=at, block_hash="0x", success=True, events=(),
                                                      fee_rao=0))]
        return asyncio.run(po._locate(batch, chain))

    # Every block that can hold it: from the one after the head it was signed on to the last of its era.
    last = birth + period - 1
    assert last > tip
    for at in {tip + 1, last}:
        for head in (at, last + 500):
            state, found, _ = located(head=head, nonce=1, at=at)
            assert state is None and found.block_number == at
    assert located(head=last, nonce=0)[0] == po.BATCH_PENDING
    assert located(head=birth + period + 1, nonce=0)[0] == po.BATCH_EXPIRED
    assert located(head=last + 500, nonce=1)[0] == po.BATCH_FOREIGN


def test_ledger_pay_refuses_a_batch_size_above_the_cap(tmp_path):
    from typer.testing import CliRunner

    from reliquary.ledger import cli

    result = CliRunner().invoke(cli.ledger_app, ["pay", "--collector-coldkey", COLLECTOR, "--collector-hotkey",
                                                 COLLECTOR_HOT, "--batch-size", "29"])
    assert result.exit_code == 2 and "28" in result.output

@pytest.mark.parametrize(("overrides", "payable"), [
    ({}, True), ({"payout_rail": "collector"}, True), ({"payout_rail": "native"}, False),
    ({"payout_rail": None}, False), ({"task_id": NATIVE}, False), ({"work_period": WORK - 1}, False),
])
def test_transfer_corroborates_archived_rail_and_identity(journal, overrides, payable):
    doc = {"task_id": PAID, "work_period": WORK, "rewards_by_hotkey": {"5A": 0.01},
           "cap": 0.5, "budget": 0.5, "max_price_per_token": 1e-8, **overrides}
    ref = ob.ArchiveRef(PAID, WORK, WORK + 1, doc, cp.period_end(WORK) + 600)
    obligations = ob.build_ledger([ref], ceilings=_ceilings(PAID)).obligations
    chain = FakeChain(stake_rao=20 * ob.RAO_PER_ALPHA, owners={"5A": "5ColdA"})
    receipt = _pass(obligations, journal, chain, collector={PAID: WORK})
    assert receipt["held"]["rail_unconfirmed"]["obligations"] == int(not payable)
    assert len(chain.submitted) == int(payable)
    _pass(obligations, journal, chain, collector={PAID: WORK})
    assert len(chain.submitted) == int(payable)


# -- a payer that signs as the collector's proxy -------------------------------------------------------------------------

PAYER = "5Payer"
_MOVED = {"module": "SubtensorModule", "event": "StakeTransferred",
          "attributes": [COLLECTOR, "5ColdA", COLLECTOR_HOT, 81, 81, 1]}
_SUCCESS = {"module": "System", "event": "ExtrinsicSuccess", "attributes": {}}


def _executed(result):
    return {"module": "Proxy", "event": "ProxyExecuted", "attributes": {"result": result}}


class ProxyChain(FakeChain):
    """The same chain when a payer signs ``Proxy.proxy``: a proxy call that ran
    its inner call succeeds whatever that call did, and one
    ``Proxy.ProxyExecuted`` event says which. ``on_submit="block"``: the proxy
    call itself is refused, before the inner call runs."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.proxies = [{"delegate": PAYER, "proxy_type": "Transfer", "delay": 0}]

    async def collector_proxies(self, block):
        return self.proxies

    async def submit(self, signed):
        if self.on_submit != "block":
            return await super().submit(signed)
        self.submitted.append(signed)
        self.land(signed, success=False, events=[{"module": "System", "event": "ExtrinsicFailed", "attributes": {}}])

    def land(self, signed, *, success=True, events=None, outcome="from success"):
        if events is not None:
            return super().land(signed, success=success, events=events, outcome=outcome)
        moved = [{"module": "SubtensorModule", "event": "StakeTransferred",
                  "attributes": [COLLECTOR, t.coldkey, COLLECTOR_HOT, 81, 81, t.amount_rao]} for t in signed.payload]
        result = {"Ok": ()} if success else {"Err": {"Module": {"index": 7, "error": "0x09000000"}}}
        super().land(signed, success=success, outcome=True,
                     events=(moved if success else []) + [_executed(result), _SUCCESS])


class FakeProxySigner(FakeSigner):
    account = PAYER       # the key that signs; ``coldkey`` stays the collector's, whose stake moves


@pytest.fixture()
def payer_journal(tmp_path):
    handle = po.Journal(tmp_path / "payer.sqlite")
    handle.initialise(collector_coldkey=COLLECTOR, netuid=81, nonce=0, reason="a first journal", payer=PAYER)
    yield handle
    handle.close()


def _proxy_pass(obligations, journal, chain, **kwargs):
    kwargs.setdefault("config", _config(payer=PAYER))
    kwargs.setdefault("signer", FakeProxySigner())
    return _pass(obligations, journal, chain, **kwargs)


def test_a_payer_pays_through_its_proxy_each_obligation_once(payer_journal):
    obligations = _ledger({PAID: {"5A": 0.01, "5B": 0.02}})
    chain = ProxyChain(stake_rao=10**12, owners=OWNERS)
    first = _proxy_pass(obligations, payer_journal, chain)
    paid = sum(o.amount_rao for o in obligations)
    assert first["stopped"] is None and first["payer"] == PAYER
    assert first["payer_proxies"] == [{"delegate": PAYER, "proxy_type": "Transfer", "delay": 0}]
    (batch,) = first["batches"]
    assert batch["state"] == po.BATCH_FINALIZED and batch["payer"] == PAYER
    assert "its proxied call succeeded" in batch["detail"] and "one per transfer" in batch["detail"]
    # The stake left the collector's coldkey; the journal notes who signed.
    assert first["paid"]["rao"] == paid and chain.stake == 10**12 - paid
    assert set(_states(payer_journal, obligations).values()) == {ob.RECONCILED}
    assert [b["payer"] for b in payer_journal.batches()] == [PAYER]
    again = _proxy_pass(obligations, payer_journal, chain)
    assert len(chain.submitted) == 1 and again["planned"]["transfers"] == 0


def test_a_collector_that_signs_itself_names_no_payer_and_reads_no_proxy(journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = FakeChain(stake_rao=10**12, owners=OWNERS)      # has no collector_proxies: it is never asked
    receipt = _pass(obligations, journal, chain)
    assert receipt["payer"] is None and "payer_proxies" not in receipt
    assert receipt["batches"][0]["payer"] is None and [b["payer"] for b in journal.batches()] == [None]


_ONE_PROXY = "must hold one proxy on the collector's coldkey, of type Transfer, and no other"


@pytest.mark.parametrize("proxies, why", [
    ([], _ONE_PROXY),                                                                   # no proxy at all
    ([{"delegate": "5Other", "proxy_type": "Transfer", "delay": 0}], _ONE_PROXY),       # another account's
    ([{"delegate": PAYER, "proxy_type": "Staking", "delay": 0}], _ONE_PROXY),           # cannot transfer
    ([{"delegate": PAYER, "proxy_type": "SmallTransfer", "delay": 0}], _ONE_PROXY),     # under 0.5 alpha each
    ([{"delegate": PAYER, "proxy_type": "Any", "delay": 0}], _ONE_PROXY),               # not the one it signs through
    ([{"delegate": PAYER, "proxy_type": "Transfer", "delay": None}], _ONE_PROXY),       # a delay that cannot be read
    ([{"delegate": PAYER, "proxy_type": "Transfer", "delay": False}], _ONE_PROXY),
    ([{"delegate": PAYER, "proxy_type": "Transfer", "delay": -1}], _ONE_PROXY),
    # The runtime runs a call under the first proxy that fits: a second one could skip the first one's limits.
    ([{"delegate": PAYER, "proxy_type": "Transfer", "delay": 0},
      {"delegate": PAYER, "proxy_type": "Any", "delay": 0}], _ONE_PROXY),
    ([{"delegate": PAYER, "proxy_type": "Transfer", "delay": 0},
      {"delegate": PAYER, "proxy_type": "Transfer", "delay": 7200}], _ONE_PROXY),
    # A proxy with a delay cannot sign Proxy.proxy: its delay is named, and its batches announced.
    ([{"delegate": PAYER, "proxy_type": "Transfer", "delay": 100}], "holds no Transfer proxy with no delay"),
])
def test_a_payer_without_its_one_transfer_proxy_and_no_delay_sends_nothing(payer_journal, proxies, why):
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = ProxyChain(stake_rao=10**12, owners=OWNERS)
    chain.proxies = proxies
    receipt = _proxy_pass(obligations, payer_journal, chain)
    assert why in receipt["stopped"] and receipt["payer_proxies"] == [p for p in proxies if p["delegate"] == PAYER]
    assert ("Proxy.add_proxy" in receipt["stopped"]) == (why == _ONE_PROXY)
    assert ("--payer-delay 100" in receipt["stopped"]) == (why != _ONE_PROXY)
    assert chain.submitted == [] and payer_journal.batches() == []
    assert receipt["planned"]["transfers"] == 1     # what it would have paid is shown, never sent


def test_a_payer_that_is_the_subnet_owners_coldkey_sends_nothing(payer_journal):
    chain = ProxyChain(stake_rao=10**12, owners=OWNERS)
    chain.subnet = (PAYER, "5OwnerHot")
    receipt = _proxy_pass(_ledger({PAID: {"5A": 0.01}}), payer_journal, chain)
    assert "the payer is the subnet owner's coldkey" in receipt["stopped"] and chain.submitted == []


@pytest.mark.parametrize("payer", ["", COLLECTOR, COLLECTOR_HOT, 5])
def test_a_payer_is_an_account_other_than_the_collectors(tmp_path, payer):
    with pytest.raises(ValueError):
        _config(payer=payer)
    if isinstance(payer, str) and payer != COLLECTOR_HOT:
        handle = po.Journal(tmp_path / "j.sqlite")
        with pytest.raises(po.PayoutError):
            handle.initialise(collector_coldkey=COLLECTOR, netuid=81, nonce=0, reason="first", payer=payer)
        handle.close()


def test_a_proxied_call_that_failed_counts_against_its_destinations_like_a_failed_batch(payer_journal):
    obligations = _ledger({PAID: {"5A": 0.01, "5B": 0.02}})
    chain = ProxyChain(stake_rao=10**12, owners=OWNERS)
    chain.refuse = {"5ColdB"}
    first = _proxy_pass(obligations, payer_journal, chain)
    # The proxy call succeeded and its inner batch_all reverted: nothing moved, both are due again.
    assert first["batches"][0]["state"] == po.BATCH_FAILED
    assert "its proxied call failed and moved no stake" in first["batches"][0]["detail"]
    assert chain.stake == 10**12 and set(_states(payer_journal, obligations).values()) == {ob.DUE}
    assert payer_journal.coldkey_attempts() == {"5ColdA": 1, "5ColdB": 1}
    second = _proxy_pass(obligations, payer_journal, chain)
    # As when the coldkey signs: each goes alone, 5A is paid and 5B fails again by itself.
    assert sorted((len(b["transfers"]), b["state"]) for b in second["batches"]) == [
        (1, po.BATCH_FAILED), (1, po.BATCH_FINALIZED)]
    assert [s.nonce for s in chain.submitted] == [0, 1, 2]


def test_a_refused_proxy_call_pays_nothing_counts_no_attempt_and_stops_the_pass(payer_journal):
    obligations = _ledger({PAID: {"5A": 0.01, "5B": 0.02}})
    chain = ProxyChain(stake_rao=10**12, owners=OWNERS, on_submit="block")
    receipt = _proxy_pass(obligations, payer_journal, chain, config=_config(payer=PAYER, batch_size=1))
    # The proxy was removed after the pass checked it: the call is refused before any transfer runs.
    (batch,) = receipt["batches"]
    assert batch["state"] == po.BATCH_BLOCKED and "before any transfer ran" in receipt["stopped"]
    assert len(chain.submitted) == 1 and chain.stake == 10**12      # the second batch was never sent
    assert set(_states(payer_journal, obligations).values()) == {ob.DUE}
    assert payer_journal.coldkey_attempts() == {}                   # no destination is to blame
    assert payer_journal.expected_nonce() == 1                      # its nonce was spent all the same
    assert receipt["paid"]["transfers"] == 0 and receipt["reported_batch_ids"] == [batch["batch_id"]]
    chain.on_submit = "include"
    paid = _proxy_pass(obligations, payer_journal, chain)
    assert paid["stopped"] is None and paid["paid"]["transfers"] == 2
    assert [s.nonce for s in chain.submitted] == [0, 1] and len(paid["batches"][0]["transfers"]) == 2


@pytest.mark.parametrize("events", [
    [_MOVED, _SUCCESS],                                                 # no ProxyExecuted event
    [_MOVED, _executed({"Ok": ()}), _executed({"Ok": ()}), _SUCCESS],   # two of them
    [_MOVED, _executed({"Maybe": 1}), _SUCCESS],                        # a result that reads as neither
    [_MOVED, _executed(None), _SUCCESS],
    [_MOVED, _executed({"Err": "BadOrigin"}), _SUCCESS],                # failed, yet stake moved
    [_SUCCESS],                                                         # what an events read that errored may give
])
def test_a_proxied_batch_whose_inner_result_is_not_plain_waits_on_a_person(payer_journal, events):
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = ProxyChain(stake_rao=10**12, owners=OWNERS, on_submit="drop")
    _proxy_pass(obligations, payer_journal, chain, wait_seconds=1.0)
    (signed,) = chain.submitted
    chain.land(signed, events=events, outcome=True)
    receipt = _proxy_pass(obligations, payer_journal, chain)
    assert receipt["recovered"][0]["state"] == po.BATCH_UNKNOWN and receipt["stopped"]
    assert set(_states(payer_journal, obligations).values()) == {ob.SUBMITTED} and len(chain.submitted) == 1
    assert receipt["planned"]["transfers"] == 0


def test_a_proxys_inner_result_is_read_from_its_event_in_each_decoded_shape():
    events = [_executed({"Ok": ()}), _executed({"Err": {"Module": {"index": 7, "error": "0x09000000"}}}),
              {"module": "Proxy", "event": "ProxyExecuted", "attributes": [{"Ok": []}]},
              _executed("Ok"), _executed(("Err", "BadOrigin")), _executed({"Ok": (), "Err": ()}), _executed(7),
              {"module": "Proxy", "event": "ProxyExecuted", "attributes": None},
              {"module": "Proxy", "event": "ProxyAdded", "attributes": {"result": {"Ok": ()}}}, _SUCCESS]
    assert [ok for ok, _ in po.proxy_results(events)] == [True, False, True, True, False, None, None, None]


def test_a_journal_signed_by_another_account_is_settled_on_nothing_and_sends_nothing(journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = ProxyChain(stake_rao=10**12, owners=OWNERS, on_submit="drop")
    _pass(obligations, journal, chain, wait_seconds=1.0)        # the collector's coldkey signed; fate unknown
    (signed,) = chain.submitted
    FakeChain.land(chain, signed)                               # and it paid
    chain.head += 200                                           # past its window
    chain.bad_nonce_reads = 9      # another account's nonce reads 0, the batch's: read so, it would look expired
    receipt = _proxy_pass(obligations, journal, chain)
    assert "signed by the collector coldkey itself, not by 5Payer:" in receipt["stopped"]
    assert receipt["recovered"] == [] and [b["state"] for b in journal.batches()] == [po.BATCH_SUBMITTED]
    assert set(_states(journal, obligations).values()) == {ob.SUBMITTED} and len(chain.submitted) == 1
    # Read with the account that signed it, it is found paid, and nothing is paid twice.
    chain.bad_nonce_reads = 0
    settled = _pass(obligations, journal, chain)
    assert settled["recovered"][0]["state"] == po.BATCH_FINALIZED and len(chain.submitted) == 1


def test_a_signer_that_is_not_the_account_the_pass_names_is_refused(journal, payer_journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = ProxyChain(stake_rao=10**12, owners=OWNERS)
    with pytest.raises(po.PayoutError):
        _pass(obligations, journal, chain, signer=FakeProxySigner())         # a payer's key, no payer named
    with pytest.raises(po.PayoutError):
        _proxy_pass(obligations, payer_journal, chain, signer=FakeSigner())  # the coldkey's, a payer named
    assert chain.submitted == []


def test_handing_the_journal_to_another_payer_is_a_persons_decision_with_its_own_nonce_count(payer_journal):
    chain = ProxyChain(stake_rao=10**12, owners=OWNERS)
    _proxy_pass(_ledger({PAID: {"5A": 0.01}}), payer_journal, chain)
    assert payer_journal.expected_nonce() == 1
    for bad in ({"payer": "5Payer2", "nonce": 0, "reason": " "}, {"payer": PAYER, "nonce": 1, "reason": "the same"},
                {"payer": COLLECTOR, "nonce": 0, "reason": "the coldkey is no payer of itself"}):
        with pytest.raises(po.PayoutError):
            payer_journal.change_payer(**bad)
    assert payer_journal.change_payer(payer="5Payer2", nonce=0, reason="the key moves to the signing host") == PAYER
    # The first payer's nonce 0 is not this one's: the count starts at the new account's nonce.
    assert payer_journal.payer() == "5Payer2" and payer_journal.expected_nonce() == 0
    assert [d["kind"] for d in payer_journal.decisions()] == ["initialise", "change-payer"]
    later = _ledger({PAID: {"5A": 0.01, "5B": 0.02}})
    stale = _proxy_pass(later, payer_journal, chain)
    assert "signed by 5Payer2, not by 5Payer:" in stale["stopped"] and len(chain.submitted) == 1
    chain.nonce, chain.proxies = 0, [{"delegate": "5Payer2", "proxy_type": "Transfer", "delay": 0}]
    second = FakeProxySigner()
    second.account = "5Payer2"
    paid = _proxy_pass(later, payer_journal, chain, config=_config(payer="5Payer2"), signer=second)
    assert paid["stopped"] is None and paid["paid"]["transfers"] == 1 and paid["batches"][0]["payer"] == "5Payer2"
    assert [(b["payer"], b["nonce"]) for b in payer_journal.batches()] == [(PAYER, 0), ("5Payer2", 0)]
    assert payer_journal.expected_nonce() == 1
    # And back to the collector's coldkey itself, at its own nonce.
    assert payer_journal.change_payer(payer=None, nonce=7, reason="the coldkey signs again") == "5Payer2"
    assert payer_journal.payer() is None and payer_journal.expected_nonce() == 7


def test_the_payer_is_not_changed_while_a_batchs_fate_is_unknown(tmp_path, payer_journal):
    chain = ProxyChain(stake_rao=10**12, owners=OWNERS, on_submit="drop")
    _proxy_pass(_ledger({PAID: {"5A": 0.01}}), payer_journal, chain, wait_seconds=1.0)
    with pytest.raises(po.PayoutError):
        payer_journal.change_payer(payer="5Payer2", nonce=0, reason="moved")
    fresh = po.Journal(tmp_path / "fresh.sqlite")
    with pytest.raises(po.PayoutError):
        fresh.change_payer(payer="5Payer2", nonce=0, reason="moved")      # never initialised
    fresh.close()


def test_a_journal_written_before_payers_reads_as_signed_by_the_coldkey(tmp_path):
    import sqlite3

    path = tmp_path / "old.sqlite"
    old = sqlite3.connect(path)
    old.executescript(po._TABLES)        # as first released: no payer column, no payer in its meta
    old.execute("INSERT INTO payout_batches(batch_id, pass_day, state, transfers, nonce, created_at, updated_at) "
                "VALUES('b1', '2026-11-28', ?, '[]', 3, 0, 0)", (po.BATCH_FINALIZED,))
    for key, value in (("collector_coldkey", COLLECTOR), ("netuid", "81"), ("base_nonce", "0")):
        old.execute("INSERT INTO payout_meta(key, value) VALUES(?, ?)", (key, value))
    old.commit()
    old.close()
    handle = po.Journal(path)
    assert handle.payer() is None and handle.batch("b1")["payer"] is None and handle.expected_nonce() == 4
    assert po.journal_mismatch(handle, _config()) is None
    assert "not by 5Payer:" in po.journal_mismatch(handle, _config(payer=PAYER))
    handle.close()


def _fake_cli_chain(monkeypatch, chain):
    from reliquary.ledger import cli

    class _Subtensor:
        async def close(self):
            return None

    async def fake_subtensor(network):
        return _Subtensor()

    asked = []
    monkeypatch.setattr(cli, "_subtensor", fake_subtensor)
    monkeypatch.setattr(cli, "_payout_chain", lambda subtensor, **kwargs: asked.append(kwargs) or chain)
    return cli, asked


def test_ledger_pay_names_the_payer_to_the_chain_the_journal_and_the_receipt(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    _registry_view(monkeypatch)
    folder = tmp_path / "archives" / PAID
    folder.mkdir(parents=True)
    doc = {"task_id": PAID, "job_id": PAID, "work_period": WORK, "rewards_by_hotkey": {"5A": 0.01}, "cap": 0.5,
           "budget": 0.5, "max_price_per_token": 1e-8, "settled_at": cp.period_end(WORK) + 600}
    (folder / f"{WORK:010d}-{WORK + 1:010d}.json").write_text(json.dumps(doc))
    cli, asked = _fake_cli_chain(monkeypatch, ProxyChain(stake_rao=10**12, owners=OWNERS))
    journal = tmp_path / "journal.sqlite"
    assert "initialised at payer 5Payer's nonce 0" in asyncio.run(cli.collect_journal_init(
        collector_coldkey=COLLECTOR, collector_hotkey=COLLECTOR_HOT, reason="a first journal", resync=False,
        journal_path=journal, receipts=tmp_path / "receipts", network="test", netuid=81, published=set(),
        payer=PAYER))
    args = ["pay", "--collector-coldkey", COLLECTOR, "--collector-hotkey", COLLECTOR_HOT, "--journal", str(journal),
            "--receipts", str(tmp_path / "receipts"), "--archives", str(tmp_path / "archives"),
            "--assume-collector", PAID, "--as-of", "2026-11-28T12:05:00"]
    result = CliRunner().invoke(cli.ledger_app, args + ["--payer", PAYER])
    assert result.exit_code == 0, result.output
    assert "signed by payer 5Payer, as a proxy of the collector's coldkey" in result.output
    assert "to pay this plan: --execute --confirm-rao" in result.output
    assert [kwargs["payer"] for kwargs in asked] == [PAYER, PAYER]
    (receipt,) = (tmp_path / "receipts").glob("payout-2026-11-28-dry-run-*.json")
    assert json.loads(receipt.read_text())["payer"] == PAYER
    # Without the payer named, the journal is another account's: the pass stops.
    direct = CliRunner().invoke(cli.ledger_app, args)
    assert direct.exit_code == 3 and "signed by 5Payer, not by the collector coldkey itself" in direct.output
    # A payer is never the collector's own key.
    for own in (COLLECTOR, COLLECTOR_HOT):
        assert CliRunner().invoke(cli.ledger_app, args + ["--payer", own]).exit_code == 2


def test_journal_init_keeps_or_hands_over_the_payer_only_when_told(tmp_path, monkeypatch, payer_journal):
    cli, asked = _fake_cli_chain(monkeypatch, ProxyChain(stake_rao=10**12, owners=OWNERS))
    payer_journal.close()

    def init(*, resync=False, **kwargs):
        return asyncio.run(cli.collect_journal_init(
            collector_coldkey=COLLECTOR, collector_hotkey=COLLECTOR_HOT, reason="checked", resync=resync,
            journal_path=payer_journal.path, receipts=tmp_path / "none", network="test", netuid=81,
            published=set(), **kwargs))

    # A re-alignment names the journal's own payer: another one, or none, is refused.
    for other in ({"payer": "5Payer2"}, {}):
        with pytest.raises(typer_bad_parameter()):
            init(resync=True, **other)
    assert "re-aligned" in init(resync=True, payer=PAYER)
    assert "handed over from 5Payer to 5Payer2" in init(change_payer=True, payer="5Payer2")
    assert "handed over from 5Payer2 to the collector coldkey" in init(change_payer=True)
    assert asked[-1]["payer"] is None
    handle = po.Journal(payer_journal.path, read_only=True)
    assert handle.payer() is None and [d["kind"] for d in handle.decisions()] == [
        "initialise", "resync", "change-payer", "change-payer"]
    handle.close()


def test_the_wallet_that_signs_is_the_account_named(monkeypatch):
    import sys

    from reliquary.ledger import cli
    from reliquary.ledger import payout_chain as pc

    class Wallet:
        def __init__(self, name, path=None):
            self.coldkeypub = SimpleNamespace(ss58_address=name)

    monkeypatch.setitem(sys.modules, "bittensor", SimpleNamespace(Wallet=Wallet))
    common = {"wallet_path": None, "netuid": 81, "collector_coldkey": COLLECTOR, "collector_hotkey": COLLECTOR_HOT}
    direct = cli._wallet_signer(None, wallet_name=COLLECTOR, **common)
    assert type(direct) is pc.WalletSigner and (direct.coldkey, direct.account) == (COLLECTOR, COLLECTOR)
    proxy = cli._wallet_signer(None, wallet_name=PAYER, payer=PAYER, **common)
    assert type(proxy) is pc.ProxySigner and (proxy.coldkey, proxy.account) == (COLLECTOR, PAYER)
    with pytest.raises(typer_bad_parameter()):
        cli._wallet_signer(None, wallet_name="5Else", payer=PAYER, **common)


# -- a payer whose proxy has a delay: each batch is announced, then executed ---------------------------------------------

DAY_BLOCKS = po.PAYER_DELAY_BLOCKS
_FAILED = {"module": "System", "event": "ExtrinsicFailed", "attributes": {}}


class Step:
    """What an extrinsic of a payer with a delay carries in the fake chain."""

    def __init__(self, kind, call_hash, transfers=()):
        self.kind, self.call_hash, self.transfers = kind, call_hash, list(transfers)


class DelayChain(ProxyChain):
    """The same chain when the payer's proxy has a delay: an announcement
    stands until it is executed or removed; an execution runs only once
    ``delay`` blocks have passed since it, and consumes it whatever the
    transfers then did."""

    def __init__(self, *, delay=DAY_BLOCKS, **kwargs):
        super().__init__(**kwargs)
        self.delay = delay
        self.proxies = [{"delegate": PAYER, "proxy_type": "Transfer", "delay": delay}]
        self.announcements = []
        self.left = []          # (an announcement another account took off the chain, the block it left in)
        self.consumed = []      # (one this journal's own extrinsic took off the chain, the block it left in)
        self.elsewhere = {}     # block: the extrinsics of other accounts in it, as extrinsics_holding lists them
        self.blockwide = {}     # block: its events that belong to no extrinsic
        self.unread = set()     # the blocks that cannot be read whole
        self.ran = {}           # this journal's own executions: the call each one's bytes hold
        self.decoded = {}       # (block, index): the proxy calls an extrinsic decodes to, None for none that do
        self.on_announce = self.on_execute = "include"

    async def payer_announcements(self, block):
        """The announcements that stood at ``block``: those that stand, and those that had not left yet."""
        gone = [a for a, at in (*self.left, *self.consumed) if block < at]
        return [dict(a) for a in (*self.announcements, *gone) if a["height"] <= block]

    def _held(self, block):
        """The extrinsics of a block: its first sets the time, then this journal's, then the other accounts'."""
        held = [{"extrinsic_hash": "0x" + hashlib.sha256(b"the time of block %d" % block).hexdigest(),
                 "bytes": "0x" + (b"\x04 the time of block %d" % block).hex(), "events": (_SUCCESS,), "calls": []}]
        held += [{"extrinsic_hash": digest, "bytes": self._own_bytes(digest), "events": inclusion.events,
                  "calls": [{"call": po.CALL_EXECUTE, "real": COLLECTOR, "delegate": PAYER,
                             "call_hash": "0x" + hashlib.blake2b(self.ran[digest], digest_size=32).hexdigest()}]
                  if digest in self.ran else []}
                 for digest, inclusion in self.blocks.get(block, [])]
        held += [{"extrinsic_hash": x["extrinsic_hash"], "bytes": x["bytes"], "events": x["inclusion"].events,
                  "calls": [{"call": x["call"], "real": x["real"], "delegate": x["delegate"],
                             "call_hash": x.get("call_hash")}]
                  if x["call"] in (po.CALL_EXECUTE, "Proxy.proxy") and x.get("real") else []}
                 for x in self.elsewhere.get(block, [])]
        return held

    async def block_read(self, block):
        """A block whole, read by its hash, with the hash of its parent."""
        self.calls.append(f"block_read {block}")
        if self.unreadable_blocks or block in self.unread:
            raise po.ChainReadError(f"block {block} could not be fetched")
        held = self._held(block)
        events = [{"index": index, **event} for index, x in enumerate(held) for event in x["events"]]
        events += [{"index": None, **event} for event in self.blockwide.get(block, ())]
        return {"hash": f"0x{block:064x}", "parent_hash": f"0x{block - 1:064x}",
                "extrinsics": [{"extrinsic_hash": x["extrinsic_hash"], "bytes": x["bytes"]} for x in held],
                "events": events}

    async def block_hash(self, block):
        return f"0x{block:064x}"

    async def proxy_calls(self, block, index):
        """The proxy calls an extrinsic decodes to: an execution's, of the call it names."""
        if (block, index) in self.decoded:
            return self.decoded[(block, index)]
        return self._held(block)[index]["calls"]

    def _own_bytes(self, digest):
        """The bytes of an extrinsic of this journal: an execution's hold the call it executes."""
        return "0x" + (b"\x84 signed by this journal: " + digest.encode() + b" " + self.ran.get(digest, b"")).hex()

    def transfer_in(self, block, coldkey, amount_rao, *, signer=COLLECTOR, origin=COLLECTOR):
        """An extrinsic of ``block`` that holds no batch's call and moves stake from ``origin`` to
        ``coldkey``: a transfer made by hand. Returns its hash."""
        raw = b"\x84 signed by " + signer.encode() + b" a transfer of %d to " % amount_rao + coldkey.encode()
        digest = "0x" + hashlib.sha256(raw + b" in block %d" % block).hexdigest()
        events = ({"module": "SubtensorModule", "event": "StakeTransferred",
                   "attributes": [origin, coldkey, COLLECTOR_HOT, 81, 81, amount_rao]}, _SUCCESS)
        self.elsewhere.setdefault(block, []).append({
            "extrinsic_hash": digest, "signer": signer, "call": "SubtensorModule.transfer_stake",
            "bytes": "0x" + raw.hex(), "delegate": None, "real": None,
            "inclusion": po.Inclusion(block_number=block, block_hash=f"0x{block:064x}", success=True, events=events)})
        return digest

    def leave(self, height, *, at):
        """The announcements made in block ``height`` leave the chain in block ``at``, by another account's doing."""
        gone = [a for a in self.announcements if a["height"] == height]
        self.announcements[:] = [a for a in self.announcements if a["height"] != height]
        self.left += [(a, at) for a in gone]

    async def extrinsics_holding(self, block, needles):
        self.calls.append(f"extrinsics_holding {block}")
        if self.unreadable_blocks:
            raise po.ChainReadError(f"block {block} could not be fetched")
        wanted = [bytes.fromhex(needle[2:]) for needle in needles]
        own = [{"extrinsic_hash": digest, "signer": PAYER, "call": po.CALL_EXECUTE, "bytes": self._own_bytes(digest),
                "delegate": PAYER, "real": COLLECTOR, "inclusion": inclusion}
               for digest, inclusion in self.blocks.get(block, []) if digest in self.ran]
        return [x for x in (*own, *self.elsewhere.get(block, []))
                if any(needle in bytes.fromhex(x["bytes"][2:]) for needle in wanted)]

    def by_another(self, batch, *, call=po.CALL_EXECUTE, signer="5Stranger", events=None, tail=b"", moved=True,
                   carries=None, delegate=PAYER, real=COLLECTOR):
        """Another account's extrinsic takes the batch's announcement off the chain, in a block of its own:
        by default a plain execution of it, which makes its transfers. Returns that extrinsic's hash.
        ``carries``: "call" or "call_hash", what its bytes hold (an execution holds the call, a rejection or
        a removal its hash). ``delegate``, ``real``: the accounts its decoded call names."""
        (standing,) = [a for a in self.announcements if a["call_hash"] == batch["call_hash"]]
        self.head += 4
        self.announcements.remove(standing)
        self.left.append((standing, self.head))
        if events is None:
            events = [{"module": "SubtensorModule", "event": "StakeTransferred",
                       "attributes": [COLLECTOR, t["coldkey"], COLLECTOR_HOT, 81, 81, t["amount_rao"]]}
                      for t in batch["transfers"]] + [_executed({"Ok": ()}), _SUCCESS]
        else:
            moved = False
        if moved:
            self.stake -= sum(t["amount_rao"] for t in batch["transfers"])
        digest = self.in_block(self.head, batch, call=call, signer=signer, events=events, tail=tail,
                               carries=carries, delegate=delegate, real=real)
        self.head += 4
        return digest

    def in_block(self, block, batch, *, call=po.CALL_EXECUTE, signer="5Stranger", events=(), tail=b"",
                 carries=None, delegate=PAYER, real=COLLECTOR, first=False):
        """One more extrinsic of another account in ``block`` that holds the batch's call or its hash, as
        ``extrinsics_holding`` lists it; ``first``: before those already there. Returns its hash."""
        carried = batch[carries or ("call" if call == po.CALL_EXECUTE or tail else "call_hash")]
        raw = b"\x84 signed by " + signer.encode() + b" " + bytes.fromhex(carried[2:]) + tail
        digest = "0x" + hashlib.sha256(raw).hexdigest()
        proxy = call.startswith("Proxy.")
        extrinsic = {
            "extrinsic_hash": digest, "signer": signer, "call": call, "bytes": "0x" + raw.hex(),
            "delegate": delegate if proxy and call != po.CALL_REMOVE else None,
            "real": real if call in (po.CALL_EXECUTE, po.CALL_REMOVE) else None,
            "call_hash": batch["call_hash"],
            "inclusion": po.Inclusion(block_number=block, block_hash=f"0x{block:064x}",
                                      success=None if not events else events[-1] is _SUCCESS,
                                      events=tuple(events))}
        held = self.elsewhere.setdefault(block, [])
        held.insert(0 if first else len(held), extrinsic)
        return digest

    def _include(self, signed, events, *, moved=0):
        self.head += 3
        self.nonce = max(self.nonce, signed.nonce + 1)
        self.stake -= moved
        success = None if not events else events[-1] is _SUCCESS
        self.blocks.setdefault(self.head, []).append(
            (signed.extrinsic_hash, po.Inclusion(block_number=self.head, block_hash=f"0x{self.head:064x}",
                                                 success=success, events=tuple(events), fee_rao=125_000,
                                                 error=None if success else "{'name': 'Unannounced'}")))

    def _run(self, signed):
        step = signed.payload
        mine = [a for a in self.announcements if a["call_hash"] == step.call_hash]
        if step.kind == "announce":
            if self.on_announce == "fail":
                return self._include(signed, [_FAILED])
            self._include(signed, [{"module": "Proxy", "event": "Announced",
                                    "attributes": {"real": COLLECTOR, "proxy": PAYER, "call_hash": step.call_hash}},
                                   _SUCCESS])
            return self.announcements.append({"real": COLLECTOR, "call_hash": step.call_hash, "height": self.head})
        if step.kind == "withdraw":
            if not mine:
                return self._include(signed, [_FAILED])     # NotFound: there is nothing to remove
            self.announcements = [a for a in self.announcements if a not in mine]
            self.consumed += [(a, self.head + 3) for a in mine]
            return self._include(signed, [_SUCCESS])
        self.ran[signed.extrinsic_hash] = _announced_call(step)
        mature = [a for a in mine if self.head + 3 - a["height"] >= self.delay]
        if not mature or self.on_execute == "refuse":
            return self._include(signed, [_FAILED])         # Unannounced, NotProxy: nothing ran, nothing consumed
        self.announcements = [a for a in self.announcements if a not in mature]
        self.consumed += [(a, self.head + 3) for a in mature]
        if self.on_execute == "revert":
            return self._include(signed, [_executed({"Err": {"Module": {"index": 7, "error": "0x09000000"}}}),
                                          _SUCCESS])
        if self.on_execute == "garbled":
            return self._include(signed, [])                # included, its events unreadable
        moved = [{"module": "SubtensorModule", "event": "StakeTransferred",
                  "attributes": [COLLECTOR, t.coldkey, COLLECTOR_HOT, 81, 81, t.amount_rao]} for t in step.transfers]
        self._include(signed, moved + [_executed({"Ok": ()}), _SUCCESS],
                      moved=sum(t.amount_rao for t in step.transfers))

    async def submit(self, signed):
        self.submitted.append(signed)
        if self.on_submit == "reject":
            raise po.PoolRejected("Invalid Transaction")
        if self.on_submit == "raise_before":
            raise ConnectionError("dropped before the node had it")
        self._run(signed)
        if self.on_submit == "raise_after_include":
            raise ConnectionError("dropped after the node had it")


def _announced_call(step):
    """The call an execution carries: the one ``FakeDelaySigner.inner_call`` gave for its transfers, whose
    hash the step names."""
    for runtime in range(8):
        body = json.dumps([runtime] + [[t.coldkey, t.amount_rao] for t in step.transfers]).encode()
        if "0x" + hashlib.blake2b(body, digest_size=32).hexdigest() == step.call_hash:
            return body
    raise AssertionError(f"no call of these transfers has hash {step.call_hash}")


class FakeDelaySigner(FakeProxySigner):
    """A payer's key when its proxy has a delay. ``runtime``: what the bytes of
    a call depend on besides its transfers."""

    runtime = 0

    async def sign(self, transfers, **kwargs):
        raise AssertionError("a payer whose proxy has a delay never signs Proxy.proxy")

    async def inner_call(self, transfers):
        body = json.dumps([self.runtime] + [[t.coldkey, t.amount_rao] for t in transfers]).encode()
        return "0x" + body.hex(), "0x" + hashlib.blake2b(body, digest_size=32).hexdigest()

    async def announced_weight(self, transfers, *, nonce, era_block, era_period):
        return await self.declared_weight(transfers, nonce=nonce, era_block=era_block, era_period=era_period)

    def _signed(self, kind, call_hash, transfers, nonce, era_block, era_period):
        body = json.dumps([kind, call_hash, nonce, era_block]).encode()
        signed = po.SignedBatch(extrinsic_hash="0x" + hashlib.sha256(body).hexdigest(), nonce=nonce,
                                era_block=era_block, era_period=era_period, payload=Step(kind, call_hash, transfers))
        self.signed.append(signed)
        return signed

    async def sign_announcement(self, call_hash, *, nonce, era_block, era_period):
        return self._signed("announce", call_hash, (), nonce, era_block, era_period)

    async def sign_announced(self, transfers, *, nonce, era_block, era_period):
        _, call_hash = await self.inner_call(transfers)
        return self._signed("execute", call_hash, transfers, nonce, era_block, era_period)

    async def sign_withdrawal(self, call_hash, *, nonce, era_block, era_period):
        return self._signed("withdraw", call_hash, (), nonce, era_block, era_period)


def _delay_pass(obligations, journal, chain, **kwargs):
    kwargs.setdefault("config", _config(payer=PAYER, payer_delay=DAY_BLOCKS))
    kwargs.setdefault("signer", FakeDelaySigner())
    return _pass(obligations, journal, chain, **kwargs)


def _sent(chain):
    return [(s.payload.kind, s.nonce) for s in chain.submitted]


def _announced(journal, chain, rewards=None):
    """Obligations, announced by a first pass; the chain is then past the delay."""
    obligations = _ledger({PAID: rewards or {"5A": 0.01}})
    receipt = _delay_pass(obligations, journal, chain)
    assert [b["state"] for b in receipt["batches"]] == [po.BATCH_ANNOUNCED] and receipt["stopped"] is None
    chain.head += DAY_BLOCKS
    return obligations


def test_a_payer_with_a_delay_announces_each_batch_then_pays_it_once_the_delay_has_passed(payer_journal):
    obligations = _ledger({PAID: {"5A": 0.01, "5B": 0.02}})
    owed = sum(o.amount_rao for o in obligations)
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    first = _delay_pass(obligations, payer_journal, chain)
    (batch,) = first["batches"]
    assert first["stopped"] is None and batch["state"] == po.BATCH_ANNOUNCED and first["payer_delay"] == DAY_BLOCKS
    (standing,) = chain.announcements
    # The receipt names the announcement as the chain holds it: anyone can compare the two.
    assert batch["announcement"]["call_hash"] == standing["call_hash"]
    assert batch["announcement"]["announced_block"] == standing["height"]
    assert batch["announcement"]["executable_from_block"] == standing["height"] + DAY_BLOCKS
    # Announced is not paid: the stake has not moved, the obligations are reserved and count as in flight.
    assert chain.stake == 10**12 and first["paid"]["rao"] == 0 and first["reported_batch_ids"] == []
    assert set(_states(payer_journal, obligations).values()) == {ob.RESERVED}
    assert payer_journal.in_flight_rao() == owed
    # A pass before the delay has passed sends nothing, and plans nothing twice.
    early = _delay_pass(obligations, payer_journal, chain)
    assert early["stopped"] is None and early["batches"] == [] and early["planned"]["transfers"] == 0
    assert [(a["batch_id"], a["status"]) for a in early["announced"]] == [(batch["batch_id"], po.ANNOUNCEMENT_WAITING)]
    assert early["announced"][0]["transfers"] == batch["transfers"] and early["in_flight_rao"] == owed
    # One block short of the delay, and no time to wait for it: nothing is sent.
    chain.head = standing["height"] + DAY_BLOCKS - 1
    short = _delay_pass(obligations, payer_journal, chain, wait_seconds=0)
    assert short["batches"] == [] and short["announced"][0]["blocks_left"] == 1 and _sent(chain) == [("announce", 0)]
    chain.head += 1
    paid = _delay_pass(obligations, payer_journal, chain)
    (done,) = paid["batches"]
    assert paid["stopped"] is None and done["state"] == po.BATCH_FINALIZED and done["batch_id"] == batch["batch_id"]
    assert "its proxied call succeeded" in done["detail"] and "one per transfer" in done["detail"]
    assert paid["paid"]["rao"] == owed and chain.stake == 10**12 - owed and chain.announcements == []
    assert paid["paid"]["fee_tao_rao"] == 2 * 125_000          # the announcement's and the execution's
    assert [e["stage"] for e in done["announcement"]["extrinsics"]] == ["announce"]
    assert paid["reported_batch_ids"] == [batch["batch_id"]]
    assert set(_states(payer_journal, obligations).values()) == {ob.RECONCILED}
    assert _sent(chain) == [("announce", 0), ("execute", 1)] and payer_journal.expected_nonce() == 2
    again = _delay_pass(obligations, payer_journal, chain)
    assert again["batches"] == [] and again["announced"] == [] and len(chain.submitted) == 2


def _moved(batch):
    """The events of the batch's transfers, as an execution of its call makes them."""
    return [{"module": "SubtensorModule", "event": "StakeTransferred",
             "attributes": [COLLECTOR, t["coldkey"], COLLECTOR_HOT, 81, 81, t["amount_rao"]]} for t in batch["transfers"]]


def test_a_transfer_by_hand_to_a_destination_holds_the_batch_until_a_person_reconciles_it(payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations = _announced(payer_journal, chain)
    by_hand = chain.head - 10
    chain.transfer_in(by_hand, "5ColdA", 1_000)
    held = _delay_pass(obligations, payer_journal, chain)
    (item,) = held["announced"]
    assert item["scan"] == ps.HOLD and f"StakeTransferred to 5ColdA in block {by_hand}, event 1" in item["detail"]
    # The pass goes on (a hold stops nothing else): it is not stopped.
    assert held["stopped"] is None
    # Not executed, not removed: the batch stays announced and its obligations reserved.
    assert held["batches"] == [] and _sent(chain) == [("announce", 0)] and len(chain.announcements) == 1
    assert set(_states(payer_journal, obligations).values()) == {ob.RESERVED}
    assert _delay_pass(obligations, payer_journal, chain)["announced"][0]["scan"] == ps.HOLD
    ps.reconcile(payer_journal, _config(payer=PAYER, payer_delay=DAY_BLOCKS), f"0x{by_hand:064x}", 1,
                 evidence="a payment by hand for another task, receipt 12")
    paid = _delay_pass(obligations, payer_journal, chain)
    assert [b["state"] for b in paid["batches"]] == [po.BATCH_FINALIZED] and "scan" not in paid["announced"][0]
    assert _sent(chain) == [("announce", 0), ("execute", 1)]


def test_an_execution_of_the_batchs_call_through_another_announcement_suspends_the_batch(payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations = _announced(payer_journal, chain)
    (batch,) = payer_journal.batches()
    at = chain.head - 5
    chain.in_block(at, batch, signer="5Delegate", delegate="5Delegate",
                   events=[*_moved(batch), _executed({"Ok": ()}), _SUCCESS])
    receipt = _delay_pass(obligations, payer_journal, chain)
    (item,) = receipt["announced"]
    assert item["scan"] == ps.SUSPEND and f"its call was executed for the collector in block {at}, event 2" in \
        item["detail"] and "by 5Delegate" in item["detail"]
    # Its announcement is removed, never executed; its obligations wait on a person.
    assert _sent(chain) == [("announce", 0), ("withdraw", 1)] and chain.announcements == []
    assert payer_journal.batches()[0]["suspend"] == item["detail"]
    assert set(_states(payer_journal, obligations).values()) == {ob.RESERVED}


class _FinalizingSigner(FakeDelaySigner):
    """The node finalizes ``blocks`` more while the pass composes the call it executes, once."""

    def __init__(self, chain, blocks):
        super().__init__()
        self.chain, self.blocks = chain, blocks

    async def inner_call(self, transfers):
        self.chain.head, self.blocks = self.chain.head + self.blocks, 0
        return await super().inner_call(transfers)


@pytest.mark.parametrize("by_hand", [False, True])
def test_an_execution_is_signed_at_the_head_the_scan_read_to_with_the_nonce_read_there(payer_journal, by_hand):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations = _announced(payer_journal, chain)
    tip, reads, nonce = chain.head, [], chain.payer_nonce
    if by_hand:
        chain.transfer_in(tip + 10, "5ColdA", 1_000)     # in a block finalized after the pass read its head

    async def payer_nonce(block):
        reads.append(block)
        return await nonce(block)

    chain.payer_nonce = payer_nonce
    signer = _FinalizingSigner(chain, 20)
    receipt = _delay_pass(obligations, payer_journal, chain, signer=signer)
    assert ps.coverage(payer_journal, COLLECTOR).cursor_block == tip + 20
    if by_hand:
        (item,) = receipt["announced"]
        assert item["scan"] == ps.HOLD and f"StakeTransferred to 5ColdA in block {tip + 10}, event 1" in item["detail"]
        assert receipt["batches"] == [] and signer.signed == []
        return
    assert [b["state"] for b in receipt["batches"]] == [po.BATCH_FINALIZED]
    era = tip + 20 - po.BIRTH_LAG_BLOCKS
    assert [(s.payload.kind, s.era_block, s.nonce) for s in signer.signed] == [("execute", era, 1)]
    # The nonce is read at the pass's head, then again at the one the scan read to, before the signature.
    assert tip + 20 in reads and reads[reads.index(tip + 20) - 1] == tip


@pytest.mark.parametrize("nonce_there", [1, 7])
def test_the_pass_signs_at_the_head_the_gate_covered_not_at_a_later_one(payer_journal, monkeypatch, nonce_there):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations = _announced(payer_journal, chain)
    tip, nonce = chain.head, chain.payer_nonce

    async def gate(journal, read, config, batch, at):
        assert at == tip
        chain.head = tip + 25                   # the node finalized more once the gate read the head it covers
        return None, tip + 20

    async def payer_nonce(block):
        return nonce_there if block == tip + 20 else await nonce(block)

    monkeypatch.setattr(ps, "gate", gate)
    chain.payer_nonce = payer_nonce
    signer = FakeDelaySigner()
    receipt = _delay_pass(obligations, payer_journal, chain, signer=signer)
    if nonce_there == 7:
        # Another extrinsic was signed with the payer's key by the head the gate covered: nothing is sent.
        assert f"the payer's nonce is 7 at block {tip + 20}; this journal expects 1" in receipt["stopped"]
        assert signer.signed == [] and receipt["batches"] == []
        return
    era = tip + 20 - po.BIRTH_LAG_BLOCKS
    assert [(s.payload.kind, s.era_block, s.nonce) for s in signer.signed] == [("execute", era, 1)]


def test_an_execution_the_scan_cannot_bring_to_the_head_is_deferred_to_the_next_pass(payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations = _announced(payer_journal, chain)
    chain.unread = {chain.head - 3}
    deferred = _delay_pass(obligations, payer_journal, chain)
    (item,) = deferred["announced"]
    assert item["scan"] == ps.DEFER and "could not be brought to the head" in item["detail"]
    assert "its obligations stay reserved, and the next pass reads again" in item["detail"]
    assert deferred["stopped"] is None and deferred["batches"] == [] and _sent(chain) == [("announce", 0)]
    assert set(_states(payer_journal, obligations).values()) == {ob.RESERVED} and len(chain.announcements) == 1
    chain.unread = set()
    paid = _delay_pass(obligations, payer_journal, chain)
    assert [b["state"] for b in paid["batches"]] == [po.BATCH_FINALIZED]


def test_a_change_of_the_collectors_coldkey_stops_the_pass(payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations = _announced(payer_journal, chain)
    at = chain.head - 2
    chain.blockwide[at] = ({"module": "SubtensorModule", "event": "ColdkeySwapped",
                            "attributes": [COLLECTOR, "5NewColdkey"]},)
    stopped = _delay_pass(obligations, payer_journal, chain)
    assert f"the collector's coldkey was swapped or emptied (SubtensorModule.ColdkeySwapped, block {at}, event 1)" \
        in stopped["stopped"]
    assert stopped["batches"] == [] and _sent(chain) == [("announce", 0)] and len(chain.announcements) == 1
    assert set(_states(payer_journal, obligations).values()) == {ob.RESERVED}


def test_an_announcement_the_signing_service_reads_on_the_chain_is_kept_and_not_sent_again(payer_journal):
    """The service gave this announcement's signature before and reads the announcement on the chain: the
    extrinsic is kept in the journal and its fate read from the chain. Sent again, the node's pool would
    refuse it as spent, and the batch would be released while its announcement stands."""
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)

    class Standing(FakeDelaySigner):
        async def sign_announcement(self, call_hash, *, nonce, era_block, era_period):
            signed = await super().sign_announcement(call_hash, nonce=nonce, era_block=era_block,
                                                     era_period=era_period)
            chain._run(signed)                              # it is on the chain already
            return po.SignedBatch(extrinsic_hash=signed.extrinsic_hash, nonce=signed.nonce,
                                  era_block=signed.era_block, era_period=signed.era_period,
                                  payload=signed.payload, on_chain=True)

    receipt = _delay_pass(obligations, payer_journal, chain, signer=Standing())
    (batch,) = receipt["batches"]
    (standing,) = chain.announcements
    assert chain.submitted == [] and receipt["stopped"] is None
    assert batch["state"] == po.BATCH_ANNOUNCED and batch["announcement"]["announced_block"] == standing["height"]
    assert set(_states(payer_journal, obligations).values()) == {ob.RESERVED}
    assert payer_journal.expected_nonce() == 1
    # It is then executed like any other.
    chain.head = standing["height"] + DAY_BLOCKS
    paid = _delay_pass(obligations, payer_journal, chain)
    assert [b["state"] for b in paid["batches"]] == [po.BATCH_FINALIZED] and _sent(chain) == [("execute", 1)]


def test_a_pass_names_each_batch_to_a_signer_that_keeps_its_own_record(payer_journal):
    """The signing service keeps what it announces: the pass tells it the journal's name for the batch and
    the plan's digest, before it asks for the announcement."""

    class Labelled(FakeDelaySigner):
        labels: list = []

        def label_batch(self, call_hash, *, batch_id, plan_digest):
            self.labels.append((call_hash, batch_id, plan_digest, len(self.signed)))

    signer = Labelled()
    signer.labels = []
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations = _ledger({PAID: {"5A": 0.01, "5B": 0.02}})
    receipt = _delay_pass(obligations, payer_journal, chain, signer=signer)
    (batch,) = receipt["batches"]
    assert batch["state"] == po.BATCH_ANNOUNCED
    assert signer.labels == [(batch["announcement"]["call_hash"], batch["batch_id"], receipt["plan_digest"], 0)]
    # An execution names nothing: the announcement did.
    chain.head += DAY_BLOCKS
    assert _delay_pass(obligations, payer_journal, chain, signer=signer)["batches"][0]["state"] == po.BATCH_FINALIZED
    assert len(signer.labels) == 1


def test_an_unattended_pass_announces_a_plan_under_its_ceiling_with_no_person(payer_journal):
    obligations = _ledger({PAID: {"5A": 0.01, "5B": 0.02}})
    owed = sum(o.amount_rao for o in obligations)
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    first = _delay_pass(obligations, payer_journal, chain, confirm=None, plan=None, auto_confirm_rao=owed)
    (batch,) = first["batches"]
    assert first["stopped"] is None and batch["state"] == po.BATCH_ANNOUNCED
    # The receipt says a rule confirmed the plan, which rule, and that no person gave figures.
    assert (first["confirmed_by"], first["auto_confirm_rao"], first["confirmed_rao"], first["confirmed_plan"]) == (
        "rule", owed, None, None)
    assert first["planned"]["rao"] == owed and _sent(chain) == [("announce", 0)]
    from reliquary.ledger.cli import render_payout

    assert (f"confirmed by rule, no person: an unattended pass announces up to {owed / 10**9:.9f} alpha"
            in render_payout(first))
    # The next day's pass executes it, as any pass does: an execution was confirmed when it was announced.
    chain.head += DAY_BLOCKS
    paid = _delay_pass(obligations, payer_journal, chain, confirm=None, plan=None, auto_confirm_rao=0)
    assert paid["stopped"] is None and paid["batches"][0]["state"] == po.BATCH_FINALIZED
    assert paid["paid"]["rao"] == owed and paid["confirmed_by"] is None and paid["planned"]["rao"] == 0
    assert _sent(chain) == [("announce", 0), ("execute", 1)]


def test_an_unattended_pass_stops_on_a_plan_above_its_ceiling_and_announces_nothing(payer_journal):
    obligations = _ledger({PAID: {"5A": 0.01, "5B": 0.02}})
    owed = sum(o.amount_rao for o in obligations)
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    stopped = _delay_pass(obligations, payer_journal, chain, confirm=None, plan=None, auto_confirm_rao=owed - 1)
    assert f"more than the {owed - 1} rao" in stopped["stopped"] and "Nothing is announced" in stopped["stopped"]
    # The message gives a person what a confirmation needs.
    assert f"--confirm-rao {owed} --confirm-plan {stopped['plan_digest']}" in stopped["stopped"]
    assert stopped["batches"] == [] and stopped["confirmed_by"] is None and chain.submitted == []
    assert payer_journal.batches() == [] and payer_journal.in_flight_rao() == 0
    # A person then confirms the same plan, and the receipt says so.
    confirmed = _delay_pass(obligations, payer_journal, chain)
    assert confirmed["stopped"] is None and confirmed["confirmed_by"] == "person"
    assert confirmed["auto_confirm_rao"] is None and _sent(chain) == [("announce", 0)]


@pytest.mark.parametrize("config, extra, message", [
    # No payer, or a payer with no delay or a short one: an unattended pass never pays at once.
    ({}, {}, "needs a payer whose proxy has a delay"),
    ({"payer": PAYER, "payer_delay": 0}, {}, "needs a payer whose proxy has a delay"),
    ({"payer": PAYER, "payer_delay": DAY_BLOCKS - 1}, {}, "needs a payer whose proxy has a delay"),
    ({"payer": PAYER, "payer_delay": DAY_BLOCKS}, {"confirm_rao": 1}, "by a person or by its ceiling, not both"),
    ({"payer": PAYER, "payer_delay": DAY_BLOCKS}, {"confirm_plan": "ab"}, "by a person or by its ceiling, not both"),
])
def test_an_unattended_pass_is_refused_without_a_full_delay_or_with_a_persons_figures(payer_journal, config,
                                                                                    extra, message):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    with pytest.raises(po.PayoutError, match=message):
        asyncio.run(po.run_pass(
            _ledger({PAID: {"5A": 0.01}}), journal=payer_journal, chain=chain, config=_config(**config),
            collector_tasks=(PAID,), pass_day=PASS_DAY, terms=TERMS, now=NOW, execute=True,
            signer=FakeDelaySigner(), auto_confirm_rao=10**12, **extra))
    for bad in (-1, 1.5, True):
        with pytest.raises(po.PayoutError, match="a number of rao >= 0"):
            asyncio.run(po.run_pass(
                _ledger({PAID: {"5A": 0.01}}), journal=payer_journal, chain=chain,
                config=_config(payer=PAYER, payer_delay=DAY_BLOCKS), collector_tasks=(PAID,), pass_day=PASS_DAY,
                terms=TERMS, now=NOW, execute=True, signer=FakeDelaySigner(), auto_confirm_rao=bad))
    assert chain.submitted == []


def test_a_dry_run_shows_what_an_execution_would_do_with_an_announced_batch_and_sends_nothing(payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations = _announced(payer_journal, chain)
    receipt = _delay_pass(obligations, payer_journal, chain, execute=False)
    assert [a["status"] for a in receipt["announced"]] == [po.ANNOUNCEMENT_READY] and receipt["stopped"] is None
    assert _sent(chain) == [("announce", 0)] and payer_journal.batches()[0]["state"] == po.BATCH_ANNOUNCED


def test_an_execution_that_never_landed_is_sent_again_and_the_batch_is_paid_once(payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations = _announced(payer_journal, chain)
    chain.on_submit = "raise_before"
    dropped = _delay_pass(obligations, payer_journal, chain, wait_seconds=0)
    assert "not final" in dropped["stopped"] and payer_journal.batches()[0]["state"] == po.BATCH_SUBMITTED
    assert set(_states(payer_journal, obligations).values()) == {ob.SUBMITTED}
    chain.on_submit = "include"
    # Inside its window it may still land: nothing is sent.
    assert "may still land" in _delay_pass(obligations, payer_journal, chain)["stopped"] and len(chain.submitted) == 2
    # Past it, it never did. Its announcement stands: the batch is announced again, never due again.
    chain.head += 200
    paid = _delay_pass(obligations, payer_journal, chain)
    assert [b["state"] for b in paid["recovered"]] == [po.BATCH_UNSENT]
    assert [b["state"] for b in paid["batches"]] == [po.BATCH_FINALIZED]
    assert chain.stake == 10**12 - obligations[0].amount_rao and paid["planned"]["transfers"] == 0
    # The execution that never landed spent no nonce.
    assert _sent(chain) == [("announce", 0), ("execute", 1), ("execute", 1)] and payer_journal.expected_nonce() == 2
    assert [(e["stage"], e["outcome"]) for e in paid["batches"][0]["announcement"]["extrinsics"]] == [
        ("announce", "landed"), ("execute", "expired")]


def test_an_execution_the_chain_refuses_is_removed_before_its_obligations_are_due_again(payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations = _announced(payer_journal, chain)
    chain.on_execute = "refuse"
    refused = _delay_pass(obligations, payer_journal, chain)
    assert [b["state"] for b in refused["batches"]] == [po.BATCH_REFUSED]
    assert "removes its announcement" in refused["stopped"] and refused["reported_batch_ids"] == []
    (batch,) = payer_journal.batches()
    # Not paid, and not released either: its announcement stands, where any account could still execute it.
    assert batch["state"] == po.BATCH_ANNOUNCED and "refused its execution" in batch["withdraw"]
    assert len(chain.announcements) == 1 and set(_states(payer_journal, obligations).values()) == {ob.RESERVED}
    chain.on_execute = "include"        # the chain would run it now: it is removed all the same
    removed = _delay_pass(obligations, payer_journal, chain)
    assert [a["status"] for a in removed["announced"]] == [po.ANNOUNCEMENT_WITHDRAW]
    assert [b["state"] for b in removed["batches"]] == [po.BATCH_WITHDRAWN] and removed["stopped"] is None
    assert chain.announcements == [] and chain.stake == 10**12 and removed["paid"]["rao"] == 0
    assert removed["reported_batch_ids"] == [batch["batch_id"]]
    row = payer_journal.rows([obligations[0].obligation_id])[obligations[0].obligation_id]
    assert row["state"] == ob.DUE and row["attempts"] == 0      # nothing was held against the destination
    # Due again: the next pass announces them anew, at the nonce after the three spent.
    again = _delay_pass(obligations, payer_journal, chain)
    assert [b["state"] for b in again["batches"]] == [po.BATCH_ANNOUNCED]
    assert _sent(chain) == [("announce", 0), ("execute", 1), ("withdraw", 2), ("announce", 3)]
    assert payer_journal.expected_nonce() == 4


def test_a_reverted_execution_consumed_its_announcement_and_counts_against_its_destinations(payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations = _announced(payer_journal, chain)
    chain.on_execute = "revert"
    receipt = _delay_pass(obligations, payer_journal, chain)
    assert [b["state"] for b in receipt["batches"]] == [po.BATCH_FAILED] and chain.announcements == []
    row = payer_journal.rows([obligations[0].obligation_id])[obligations[0].obligation_id]
    assert row["state"] == ob.DUE and row["attempts"] == 1 and chain.stake == 10**12


def test_a_call_the_runtime_no_longer_composes_is_removed_never_executed(payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations = _announced(payer_journal, chain)
    upgraded = FakeDelaySigner()
    upgraded.runtime = 1
    receipt = _delay_pass(obligations, payer_journal, chain, signer=upgraded)
    assert [b["state"] for b in receipt["batches"]] == [po.BATCH_WITHDRAWN]
    assert _sent(chain) == [("announce", 0), ("withdraw", 1)] and chain.stake == 10**12 and chain.announcements == []
    assert "runtime changed" in payer_journal.batches()[0]["withdraw"]
    assert set(_states(payer_journal, obligations).values()) == {ob.DUE}


@pytest.mark.parametrize("landed", [True, False])
def test_an_announcement_gone_from_the_chain_waits_on_a_person(payer_journal, landed):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations = _announced(payer_journal, chain)
    chain.announcements.clear()     # the collector's coldkey rejected it, or another account executed it
    receipt = _delay_pass(obligations, payer_journal, chain)
    assert "neither executed nor removed it" in receipt["stopped"] and _sent(chain) == [("announce", 0)]
    assert [a["status"] for a in receipt["announced"]] == [po.ANNOUNCEMENT_GONE]
    (batch,) = payer_journal.batches()
    assert batch["state"] == po.BATCH_UNKNOWN and batch["gone_block"] == chain.head
    assert set(_states(payer_journal, obligations).values()) == {ob.RESERVED}
    assert "wait on a person" in _delay_pass(obligations, payer_journal, chain)["stopped"]
    payer_journal.settle_by_hand(batch["batch_id"], landed=landed, evidence="block 28300 read")
    assert set(_states(payer_journal, obligations).values()) == {ob.FINALIZED if landed else ob.DUE}
    assert _delay_pass(obligations, payer_journal, chain)["planned"]["transfers"] == (0 if landed else 1)


def test_a_batch_whose_announcement_may_stand_is_never_settled_as_paying_nothing(payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations = _announced(payer_journal, chain)
    chain.on_submit = "raise_before"
    _delay_pass(obligations, payer_journal, chain, wait_seconds=0)      # its execution is signed, and never lands
    chain.foreign()                                                     # another extrinsic takes its nonce
    chain.on_submit = "include"
    assert "wait on a person" in _delay_pass(obligations, payer_journal, chain)["stopped"]
    (batch,) = payer_journal.batches()
    assert batch["state"] == po.BATCH_FOREIGN and len(chain.announcements) == 1
    with pytest.raises(po.PayoutError, match="any account may execute it"):
        payer_journal.settle_by_hand(batch["batch_id"], landed=False, evidence="nonce 1 went to a remark")
    assert set(_states(payer_journal, obligations).values()) == {ob.SUBMITTED}
    # A person has it removed instead: released only once the removal landed.
    payer_journal.withdraw(batch["batch_id"], reason="nonce 1 went to a remark; not executed", by_person=True)
    assert set(_states(payer_journal, obligations).values()) == {ob.RESERVED}
    removed = _delay_pass(obligations, payer_journal, chain)
    assert [b["state"] for b in removed["batches"]] == [po.BATCH_WITHDRAWN] and chain.announcements == []
    assert set(_states(payer_journal, obligations).values()) == {ob.DUE} and chain.stake == 10**12
    # The announcement, the nonce another extrinsic took, the removal.
    assert _sent(chain) == [("announce", 0), ("execute", 1), ("withdraw", 2)] and payer_journal.expected_nonce() == 3
    assert payer_journal.decisions()[-1]["kind"] == "withdraw"


def test_an_execution_of_unreadable_outcome_is_settled_as_paying_nothing_only_once_read_gone(payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations = _announced(payer_journal, chain)
    chain.on_execute = "garbled"
    receipt = _delay_pass(obligations, payer_journal, chain)
    assert [b["state"] for b in receipt["batches"]] == [po.BATCH_UNKNOWN] and receipt["stopped"]
    (batch,) = payer_journal.batches()
    with pytest.raises(po.PayoutError, match="no pass has read its announcement gone"):
        payer_journal.settle_by_hand(batch["batch_id"], landed=False, evidence="ProxyExecuted Err in block 28203")
    payer_journal.withdraw(batch["batch_id"], reason="ProxyExecuted Err in block 28203", by_person=True)
    # Nothing is left to remove: the pass reads it gone, sends nothing, and a person may then say it paid nothing.
    gone = _delay_pass(obligations, payer_journal, chain)
    assert "neither executed nor removed it" in gone["stopped"] and len(chain.submitted) == 2
    payer_journal.settle_by_hand(batch["batch_id"], landed=False, evidence="ProxyExecuted Err in block 28203")
    assert set(_states(payer_journal, obligations).values()) == {ob.DUE}
    assert payer_journal.expected_nonce() == 2      # the unreadable execution was included: its nonce is spent


def test_a_removal_with_nothing_left_to_remove_waits_on_a_person(payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations = _announced(payer_journal, chain)
    (batch,) = payer_journal.batches()
    payer_journal.withdraw(batch["batch_id"], reason="a dispute on 5A's work", by_person=True)

    async def raced(block):
        # The announcement is read standing, then executed by another account before the removal lands.
        chain.announcements, standing = [], chain.announcements
        return standing

    chain.payer_announcements = raced
    receipt = _delay_pass(obligations, payer_journal, chain, execute=True, confirm=0,
                          plan=po.plan_digest([]))
    assert [b["state"] for b in receipt["batches"]] == [po.BATCH_UNKNOWN]
    assert "no longer there" in receipt["stopped"] and set(_states(payer_journal, obligations).values()) == {ob.RESERVED}


def test_a_person_withdraws_an_announced_batch_and_it_is_removed_not_executed(payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations = _announced(payer_journal, chain)
    (batch,) = payer_journal.batches()
    with pytest.raises(po.PayoutError, match="say why"):
        payer_journal.withdraw(batch["batch_id"], reason=" ", by_person=True)
    payer_journal.withdraw(batch["batch_id"], reason="a dispute on 5A's work", by_person=True)
    receipt = _delay_pass(obligations, payer_journal, chain)
    assert [b["state"] for b in receipt["batches"]] == [po.BATCH_WITHDRAWN]
    assert _sent(chain) == [("announce", 0), ("withdraw", 1)] and chain.stake == 10**12
    assert set(_states(payer_journal, obligations).values()) == {ob.DUE}
    with pytest.raises(po.PayoutError, match="not an announced batch"):
        payer_journal.withdraw(batch["batch_id"], reason="twice", by_person=True)


def test_a_batch_paid_in_one_extrinsic_is_never_withdrawn(journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = FakeChain(stake_rao=10**12, owners=OWNERS, on_submit="drop")
    _pass(obligations, journal, chain, wait_seconds=1.0)
    chain.land(chain.submitted[0], events=[], outcome=None)
    _pass(obligations, journal, chain)
    (batch,) = journal.needs_person()
    with pytest.raises(po.PayoutError, match="not an announced batch"):
        journal.withdraw(batch["batch_id"], reason="no", by_person=True)
    journal.settle_by_hand(batch["batch_id"], landed=False, evidence="block read: no transfer")    # as before
    assert set(_states(journal, obligations).values()) == {ob.DUE}


def test_two_batches_of_one_call_are_never_announced_together(payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    first = _ledger({PAID: {"5A": 0.01}})
    _delay_pass(first, payer_journal, chain)
    # The next day's work owes the same destination the same amount: the very same call.
    later = _ledger({PAID: {"5A": 0.01}}, work=WORK + 20)
    assert later[0].amount_rao == first[0].amount_rao and later[0].obligation_id != first[0].obligation_id
    both, next_day = list(first) + list(later), {"day": date(2026, 11, 29), "now": NOW + 86_400}
    receipt = _delay_pass(both, payer_journal, chain, **next_day)
    assert "the very call" in receipt["stopped"] and _sent(chain) == [("announce", 0)]
    assert _states(payer_journal, later) == {} and len(payer_journal.batches()) == 1
    # Once the first is paid, the second is announced.
    chain.head += DAY_BLOCKS
    receipt = _delay_pass(both, payer_journal, chain, **next_day)
    assert [b["state"] for b in receipt["batches"]] == [po.BATCH_FINALIZED, po.BATCH_ANNOUNCED]
    assert _sent(chain) == [("announce", 0), ("execute", 1), ("announce", 2)] and len(chain.announcements) == 1


def test_an_announcement_the_chain_refuses_announced_nothing(payer_journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    chain.on_announce = "fail"
    receipt = _delay_pass(obligations, payer_journal, chain)
    assert [b["state"] for b in receipt["batches"]] == [po.BATCH_BLOCKED]
    assert "its announcement was refused" in receipt["stopped"] and chain.announcements == []
    row = payer_journal.rows([obligations[0].obligation_id])[obligations[0].obligation_id]
    assert row["state"] == ob.DUE and row["attempts"] == 0 and payer_journal.expected_nonce() == 1


def test_a_send_that_raised_and_a_pool_that_refuses_leave_an_announced_batch_as_the_chain_has_it(payer_journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    chain.on_submit = "raise_after_include"
    receipt = _delay_pass(obligations, payer_journal, chain)
    assert [b["state"] for b in receipt["batches"]] == [po.BATCH_ANNOUNCED] and len(chain.announcements) == 1
    chain.head += DAY_BLOCKS
    chain.on_submit = "reject"
    refused = _delay_pass(obligations, payer_journal, chain)
    (entry,) = refused["batches"]
    assert entry["state"] == po.BATCH_UNSENT and entry["refused_by_pool"] and "due again" not in refused["stopped"]
    assert payer_journal.batches()[0]["state"] == po.BATCH_ANNOUNCED and payer_journal.batches()[0]["withdraw"] is None
    assert set(_states(payer_journal, obligations).values()) == {ob.RESERVED}
    chain.on_submit = "include"
    assert [b["state"] for b in _delay_pass(obligations, payer_journal, chain)["batches"]] == [po.BATCH_FINALIZED]
    # A node that refuses an announcement never had it: nothing stands, its obligations are due again.
    more = _ledger({PAID: {"5B": 0.02}})
    chain.on_submit = "reject"
    refused = _delay_pass(more, payer_journal, chain)
    assert refused["batches"][0]["state"] == po.BATCH_EXPIRED and "due again" in refused["stopped"]
    assert set(_states(payer_journal, more).values()) == {ob.DUE} and chain.announcements == []


@pytest.mark.parametrize("behind", [po.BIRTH_LAG_BLOCKS, po.BIRTH_LAG_BLOCKS + 1])
@pytest.mark.parametrize("kind", ["announce", "execute", "withdraw"])
def test_an_announcement_its_execution_and_its_removal_are_taken_by_a_node_a_few_blocks_behind(
        payer_journal, kind, behind):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations = _ledger({PAID: {"5A": 0.01}}) if kind == "announce" else _announced(payer_journal, chain)
    if kind == "withdraw":
        payer_journal.withdraw(payer_journal.batches()[0]["batch_id"], reason="a person took it back")
    head, submit = chain.head, chain.submit
    _node_behind(chain, behind)
    receipt = _delay_pass(obligations, payer_journal, chain)
    entry, signed = receipt["batches"][0], next(s for s in chain.submitted if s.payload.kind == kind)
    assert signed.era_block == head - po.BIRTH_LAG_BLOCKS
    if behind <= po.BIRTH_LAG_BLOCKS:
        assert entry["state"] == {"announce": po.BATCH_ANNOUNCED, "execute": po.BATCH_FINALIZED,
                                  "withdraw": po.BATCH_WITHDRAWN}[kind]
        return
    assert entry["refused_by_pool"] and BAD_PROOF in entry["detail"] and BAD_PROOF in receipt["stopped"]
    assert entry["state"] == (po.BATCH_EXPIRED if kind == "announce" else po.BATCH_UNSENT)
    assert [s.payload.kind for s in chain.submitted].count(kind) == 1      # not sent again in the same pass
    if kind == "execute":
        # As on 2026-12-08: the announcement stands, and the next pass, on a node at the head, pays it once.
        chain.submit = submit
        assert [b["state"] for b in _delay_pass(obligations, payer_journal, chain)["batches"]] == [po.BATCH_FINALIZED]
        assert chain.stake == 10**12 - obligations[0].amount_rao


@pytest.mark.parametrize("kind", ["announce", "execute"])
@pytest.mark.parametrize("data", ["Transaction has a bad signature", None])
def test_the_nodes_reason_for_a_refusal_reads_in_the_receipt_and_on_the_stopped_line(payer_journal, tmp_path, kind,
                                                                                     data):
    """From the node's answer to what a person reads: nothing else keeps it, the SDK's log least of all."""
    from reliquary.ledger.cli import render_payout
    from tests.unit.test_ledger_payout_chain import submit_to_a_node

    chain, requests = DelayChain(stake_rao=10**12, owners=OWNERS), []
    obligations = _ledger({PAID: {"5A": 0.01}}) if kind == "announce" else _announced(payer_journal, chain)
    error = {"code": 1010, "message": "Invalid Transaction", **({} if data is None else {"data": data})}

    async def refused(signed):
        assert signed.payload.kind == kind
        await submit_to_a_node({"error": error}, requests)

    chain.submit = refused
    receipt = _delay_pass(obligations, payer_journal, chain)
    said = "never sent: Invalid Transaction" + (f": {data}" if data else "")
    written = json.loads(po.write_receipt(receipt, tmp_path / "receipts").read_text())
    (batch,), (line,) = written["batches"], [ln for ln in render_payout(receipt).splitlines() if "STOPPED: " in ln]
    assert said in batch["detail"] and said in written["stopped"] and said in line
    assert payer_journal.batch(batch["batch_id"])["detail"] == batch["detail"]
    assert len(requests) == 1      # sent once, and not again in the same pass


@pytest.mark.parametrize("included", [True, False])
def test_an_error_that_is_no_refusal_leaves_the_executions_fate_to_the_chain(payer_journal, included):
    from tests.unit.test_ledger_payout_chain import submit_to_a_node

    chain, requests = DelayChain(stake_rao=10**12, owners=OWNERS), []
    obligations, submit = _announced(payer_journal, chain), chain.submit

    async def answered(signed):
        if included:
            await submit(signed)
        await submit_to_a_node({"error": {"code": -32603, "message": "Internal error", "data": "busy"}}, requests)

    chain.submit = answered
    receipt = _delay_pass(obligations, payer_journal, chain)
    (batch,) = receipt["batches"]
    assert not batch.get("refused_by_pool") and len(requests) == 1
    if included:
        assert batch["state"] == po.BATCH_FINALIZED and chain.stake == 10**12 - obligations[0].amount_rao
    else:
        # Not on the node's word: only once the chain is past its era with its nonce unused.
        assert batch["state"] == po.BATCH_UNSENT and chain.stake == 10**12
        assert "past its window" in batch["detail"] and chain.head > batch["era_block"] + batch["era_period"]


def test_a_pass_that_died_after_announcing_is_settled_by_the_next_one(payer_journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    chain.on_submit = "raise_before"
    first = _delay_pass(obligations, payer_journal, chain, wait_seconds=0)
    assert "not final" in first["stopped"] and payer_journal.batches()[0]["state"] == po.BATCH_ANNOUNCING
    chain._run(chain.submitted[0])      # it reached the chain after all
    chain.on_submit = "include"
    second = _delay_pass(obligations, payer_journal, chain)
    assert [b["state"] for b in second["recovered"]] == [po.BATCH_ANNOUNCED] and second["batches"] == []
    assert [a["status"] for a in second["announced"]] == [po.ANNOUNCEMENT_WAITING] and len(chain.submitted) == 1


def test_obligations_announced_ahead_are_executed_only_once_due(payer_journal, journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    due_at = obligations[0].due_at
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    eve = {"day": date(2026, 11, 27), "now": due_at - 86_400 + 300}
    # Without a lead, the eve's pass sees nothing due.
    assert _delay_pass(obligations, payer_journal, chain, **eve)["planned"]["transfers"] == 0
    ahead = {**eve, "announce_lead_seconds": 86_400.0}
    receipt = _delay_pass(obligations, payer_journal, chain, **ahead)
    assert [b["state"] for b in receipt["batches"]] == [po.BATCH_ANNOUNCED]
    assert receipt["batches"][0]["announcement"]["not_before"] == due_at
    # Past its delay, but not due yet: it waits.
    chain.head += DAY_BLOCKS
    early = _delay_pass(obligations, payer_journal, chain, **{**ahead, "now": due_at - 60})
    assert [a["status"] for a in early["announced"]] == [po.ANNOUNCEMENT_WAITING] and early["batches"] == []
    assert "due only at 2026-11-28T12:00:00Z" in early["announced"][0]["detail"]
    paid = _delay_pass(obligations, payer_journal, chain, announce_lead_seconds=86_400.0)
    assert [b["state"] for b in paid["batches"]] == [po.BATCH_FINALIZED]
    # Work whose day is still open is never announced, whatever the lead; and only a delay announces ahead.
    open_day = {"day": date(2026, 11, 26), "now": obligations[0].earned_at + 60, "announce_lead_seconds": 5e5}
    assert ob.state_at(obligations[0], open_day["now"]) == ob.EARNED
    assert _delay_pass(_ledger({PAID: {"5B": 0.02}}), payer_journal, chain, **open_day)["planned"]["transfers"] == 0
    with pytest.raises(po.PayoutError, match="only by a payer whose proxy has a delay"):
        _pass(obligations, journal, FakeChain(stake_rao=10**12, owners=OWNERS), announce_lead_seconds=3600.0)
    with pytest.raises(po.PayoutError, match="announce_lead_seconds"):
        _delay_pass(obligations, payer_journal, chain, announce_lead_seconds=float("nan"))


def _journal(tmp_path, name, payer=None):
    handle = po.Journal(tmp_path / f"{name}.sqlite")
    handle.initialise(collector_coldkey=COLLECTOR, netuid=81, nonce=0, reason="a first journal", payer=payer)
    return handle


def test_from_ten_percent_only_a_payer_with_a_days_delay_sends(tmp_path):
    obligations = _ledger({PAID: {"5A": 0.01}})
    ten = ((0, 0.01), (20_000, 0.10))       # the fake chain's head is past block 20,000

    def stopped(name, run, chain, **kwargs):
        handle = _journal(tmp_path, name, payer=kwargs.pop("payer", PAYER))
        try:
            receipt = run(obligations, handle, chain, payout_tiers=kwargs.pop("tiers", ten), **kwargs)
            assert receipt["collector_fraction"] == (0.10 if "from 10% on" in (receipt["stopped"] or "") else
                                                     receipt["collector_fraction"])
            return receipt["stopped"], chain.submitted
        finally:
            handle.close()

    # The collector's coldkey signing itself, a payer with no delay, a delay under a day, a delay not named.
    why, sent = stopped("direct", _pass, FakeChain(stake_rao=10**12, owners=OWNERS), payer=None)
    assert "from 10% on" in why and "names no payer" in why and sent == []
    why, sent = stopped("no-delay", _proxy_pass, ProxyChain(stake_rao=10**12, owners=OWNERS))
    assert "from 10% on" in why and "the chain shows 0" in why and sent == []
    short = _config(payer=PAYER, payer_delay=DAY_BLOCKS - 1)
    why, sent = stopped("short", _delay_pass, DelayChain(stake_rao=10**12, owners=OWNERS, delay=DAY_BLOCKS - 1),
                        config=short)
    assert "from 10% on" in why and sent == []
    why, sent = stopped("unnamed", _delay_pass, DelayChain(stake_rao=10**12, owners=OWNERS),
                        config=_config(payer=PAYER, payer_delay=100))
    assert "from 10% on" in why and "names a delay of 100" in why and sent == []
    # A day's delay, named: it announces.
    why, sent = stopped("day", _delay_pass, DelayChain(stake_rao=10**12, owners=OWNERS))
    assert why is None and [s.payload.kind for s in sent] == ["announce"]
    # Under ten percent, or before the tier's block, a payer with no delay pays as before.
    for name, tiers in (("one", ((0, 0.01),)), ("later", ((0, 0.01), (10**9, 1.0))), ("none", ())):
        why, sent = stopped(name, _proxy_pass, ProxyChain(stake_rao=10**12, owners=OWNERS), tiers=tiers)
        assert why is None and len(sent) == 1


@pytest.mark.parametrize("delay, asked, why", [
    (100, DAY_BLOCKS, f"under the {DAY_BLOCKS} this pass asks for"),
    (DAY_BLOCKS, 0, f"--payer-delay {DAY_BLOCKS}"),
])
def test_a_delay_under_the_one_asked_or_not_named_sends_nothing(payer_journal, delay, asked, why):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS, delay=delay)
    receipt = _delay_pass(_ledger({PAID: {"5A": 0.01}}), payer_journal, chain,
                          config=_config(payer=PAYER, payer_delay=asked))
    assert why in receipt["stopped"] and chain.submitted == [] and receipt["payer_delay"] == delay


def test_a_delay_is_a_payers_and_its_signer_must_know_how_to_announce(payer_journal):
    with pytest.raises(ValueError, match="payer_delay"):
        _config(payer_delay=DAY_BLOCKS)
    with pytest.raises(ValueError, match="payer_delay"):
        _config(payer=PAYER, payer_delay=-1)
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    with pytest.raises(po.PayoutError, match="cannot announce"):
        _delay_pass(_ledger({PAID: {"5A": 0.01}}), payer_journal, chain, signer=FakeProxySigner())
    assert chain.submitted == [] and payer_journal.batches() == []


def test_a_journal_with_announced_batches_is_not_handed_to_another_payer(payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    _announced(payer_journal, chain)
    with pytest.raises(po.PayoutError, match="only it can execute or remove"):
        payer_journal.change_payer(payer="5Other", nonce=0, reason="rotation")
    assert payer_journal.payer() == PAYER


def test_announcement_status_reads_the_oldest_standing_announcement_of_the_collectors():
    batch = {"call_hash": "0xAB", "withdraw": None, "not_before": 100.0}
    known = {"collector_coldkey": COLLECTOR, "head": 8_000, "delay": DAY_BLOCKS, "now": 200.0}
    mine = {"real": COLLECTOR, "call_hash": "0xab", "height": 800}
    assert po.announcement_status(batch, [mine], **known)[::2] == (po.ANNOUNCEMENT_READY, 8_000)
    assert po.announcement_status(batch, [mine], **{**known, "head": 7_999})[0] == po.ANNOUNCEMENT_WAITING
    assert po.announcement_status(batch, [mine], **{**known, "now": 99.0})[0] == po.ANNOUNCEMENT_WAITING
    assert po.announcement_status(batch, [mine], **{**known, "delay": None})[0] == po.ANNOUNCEMENT_WAITING
    assert po.announcement_status(batch, [{**mine, "height": 900}, mine], **known)[2] == 8_000
    # Another account's announcement of the same hash, or another hash, is not this batch's.
    for other in ({**mine, "real": "5Other"}, {**mine, "call_hash": "0xac"}):
        assert po.announcement_status(batch, [other], **known)[0] == po.ANNOUNCEMENT_GONE
    assert po.announcement_status({**batch, "withdraw": "a dispute"}, [mine], **known)[0] == po.ANNOUNCEMENT_WITHDRAW
    assert po.announcement_status({**batch, "withdraw": "a dispute"}, [], **known)[0] == po.ANNOUNCEMENT_GONE


def test_ledger_pay_names_the_delay_and_shows_what_is_announced(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    _registry_view(monkeypatch)
    folder = tmp_path / "archives" / PAID
    folder.mkdir(parents=True)
    doc = {"task_id": PAID, "job_id": PAID, "work_period": WORK, "rewards_by_hotkey": {"5A": 0.01}, "cap": 0.5,
           "budget": 0.5, "max_price_per_token": 1e-8, "settled_at": cp.period_end(WORK) + 600}
    (folder / f"{WORK:010d}-{WORK + 1:010d}.json").write_text(json.dumps(doc))
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    cli, _ = _fake_cli_chain(monkeypatch, chain)
    journal = tmp_path / "journal.sqlite"
    handle = po.Journal(journal)
    handle.initialise(collector_coldkey=COLLECTOR, netuid=81, nonce=0, reason="a first journal", payer=PAYER)
    obligations = _announced(handle, chain)
    (batch,) = handle.batches()
    handle.close()
    args = ["pay", "--collector-coldkey", COLLECTOR, "--collector-hotkey", COLLECTOR_HOT, "--journal", str(journal),
            "--receipts", str(tmp_path / "receipts"), "--archives", str(tmp_path / "archives"),
            "--assume-collector", PAID, "--as-of", "2026-11-28T12:05:00", "--payer", PAYER]
    from unittest.mock import AsyncMock

    from reliquary.ledger import receipts as rc

    # The public index lists no announcement: the dry run says the batch would not be executed, and writes
    # no receipt for it. The index is read in the bucket named.
    listed = AsyncMock(return_value=set())
    monkeypatch.setattr(rc, "published_announcements", listed)
    unlisted = CliRunner().invoke(cli.ledger_app, args + ["--payer-delay", str(DAY_BLOCKS), "--bucket",
                                                          "payouts-public"])
    assert unlisted.exit_code == 0, unlisted.output
    assert "its announcement is not in the published index: it is not executed until" in unlisted.output
    assert listed.await_args.kwargs == {"bucket": "payouts-public"}
    (first,) = (tmp_path / "receipts").glob("payout-*.json")
    assert json.loads(first.read_text())["unpublished_announcements"] == [batch["batch_id"]]
    first.unlink()
    listed.return_value = {po.announcement_key(batch)}
    result = CliRunner().invoke(cli.ledger_app, args + ["--payer-delay", str(DAY_BLOCKS)])
    assert result.exit_code == 0, result.output
    assert listed.await_args.kwargs == {"bucket": None} and "not in the published index" not in result.output
    assert f"with a delay of {DAY_BLOCKS} block(s): batches are announced, then executed" in result.output
    assert f"announced batch {batch['batch_id']} (1 transfer(s)" in result.output
    assert f"call {batch['call_hash']}) ready" in result.output
    (receipt,) = (tmp_path / "receipts").glob("payout-2026-11-28-dry-run-*.json")
    written = json.loads(receipt.read_text())
    assert written["announced"][0]["published"] is True and written["unpublished_announcements"] == []
    assert written["announcement_receipts"] == {"rebuilt": [], "published": 0}
    assert written["payer_delay_min"] == DAY_BLOCKS and written["payer_delay"] == DAY_BLOCKS
    assert written["collector_fraction"] == 0.0 and written["announce_lead_seconds"] == 0.0
    assert [a["announcement"]["call_hash"] for a in written["announced"]] == [batch["call_hash"]]
    # Its delay not named, a proxy with one sends nothing.
    unnamed = CliRunner().invoke(cli.ledger_app, args)
    assert unnamed.exit_code == 3 and f"--payer-delay {DAY_BLOCKS}" in unnamed.output
    # A delay is a payer's, and a lead goes with a delay; a dry run may preview another lead, an execution not.
    no_payer = [a for a in args if a not in ("--payer", PAYER)]
    assert CliRunner().invoke(cli.ledger_app, no_payer + ["--payer-delay", "7200"]).exit_code == 2
    assert CliRunner().invoke(cli.ledger_app, args + ["--announce-lead-hours", "24"]).exit_code == 2
    other = CliRunner().invoke(cli.ledger_app, args + ["--payer-delay", "7200", "--announce-lead-hours", "24"])
    assert other.exit_code == 0, other.output
    assert sorted(json.loads(path.read_text())["announce_lead_seconds"]
                  for path in (tmp_path / "receipts").glob("payout-*.json")
                  if json.loads(path.read_text())["stopped"] is None) == [0.0, 86_400.0]
    live = ["pay", "--collector-coldkey", COLLECTOR, "--collector-hotkey", COLLECTOR_HOT, "--payer", PAYER,
            "--execute", "--wallet-name", "payer"]
    for unapproved in (["--payer-delay", "7200", "--announce-lead-hours", "24"],
                       ["--payer-delay", "7200", "--announce-lead-hours", "12"], ["--announce-lead-hours", "24"]):
        assert CliRunner().invoke(cli.ledger_app, live + unapproved).exit_code == 2
    assert obligations and len(chain.submitted) == 1      # nothing was sent by any of these


def test_ledger_withdraw_is_a_persons_decision_kept_with_its_reason(tmp_path, payer_journal):
    from typer.testing import CliRunner

    from reliquary.ledger import cli

    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations = _announced(payer_journal, chain)
    (batch,) = payer_journal.batches()
    payer_journal.close()
    args = ["withdraw", batch["batch_id"], "--journal", str(payer_journal.path)]
    assert CliRunner().invoke(cli.ledger_app, args).exit_code == 2                      # no reason given
    result = CliRunner().invoke(cli.ledger_app, args + ["--reason", "a dispute on 5A's work"])
    assert result.exit_code == 0 and "removed by the next pass" in result.output
    assert CliRunner().invoke(cli.ledger_app, ["withdraw", "no-such-batch", "--journal", str(payer_journal.path),
                                               "--reason", "x"]).exit_code == 2
    handle = po.Journal(payer_journal.path)
    try:
        assert handle.batches()[0]["withdraw"] == "a dispute on 5A's work"
        assert handle.decisions()[-1]["evidence"] == "a dispute on 5A's work" and len(chain.submitted) == 1
        receipt = _delay_pass(obligations, handle, chain)
        assert [b["state"] for b in receipt["batches"]] == [po.BATCH_WITHDRAWN]
    finally:
        handle.close()


def test_a_journal_written_before_announcements_reads_and_pays_as_before(tmp_path):
    import sqlite3

    path = tmp_path / "old.sqlite"
    handle = po.Journal(path)
    handle.initialise(collector_coldkey=COLLECTOR, netuid=81, nonce=0, reason="a first journal")
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = FakeChain(stake_rao=10**12, owners=OWNERS)
    _pass(obligations, handle, chain)
    handle.close()
    # The journal as it was before these columns and the log of extrinsics existed.
    db = sqlite3.connect(path)
    db.execute("DROP TABLE payout_extrinsics")
    for column in ("stage", "call", "call_hash", "delay", "not_before", "announced_block", "withdraw", "gone_block"):
        db.execute(f"ALTER TABLE payout_batches DROP COLUMN {column}")
    db.commit()
    db.close()
    handle = po.Journal(path)
    try:
        (batch,) = handle.batches()
        assert batch["state"] == po.BATCH_FINALIZED and batch["call_hash"] is None and batch["history"] == []
        assert handle.expected_nonce() == 1 and handle.announced() == [] and handle.open_calls() == {}
        more = _ledger({PAID: {"5B": 0.02}})
        assert [b["state"] for b in _pass(more, handle, chain)["batches"]] == [po.BATCH_FINALIZED]
        assert handle.expected_nonce() == 2
    finally:
        handle.close()


def test_an_announcement_this_journal_does_not_hold_as_open_stops_the_pass(payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations = _announced(payer_journal, chain)
    # The payer's announcements for another account are not this journal's business.
    chain.announcements.append({"real": "5Other", "call_hash": "0x" + "22" * 32, "height": 21_010})
    assert _delay_pass(obligations, payer_journal, chain, execute=False)["stray_announcements"] == []
    # One on the collector's coldkey that no open batch made: the payer's key was used outside this journal,
    # or an announcement outlived its proxy. Nothing is sent, the batch that is ready included.
    stray = {"real": COLLECTOR, "call_hash": "0x" + "11" * 32, "height": 21_010}
    chain.announcements.append(stray)
    receipt = _delay_pass(obligations, payer_journal, chain)
    assert "does not hold as open" in receipt["stopped"] and stray["call_hash"] in receipt["stopped"]
    assert receipt["stray_announcements"] == [stray] and _sent(chain) == [("announce", 0)]
    assert [a["status"] for a in receipt["announced"]] == [po.ANNOUNCEMENT_READY]
    chain.announcements.remove(stray)       # the collector's coldkey rejected it
    paid = _delay_pass(obligations, payer_journal, chain)
    assert paid["stopped"] is None and [b["state"] for b in paid["batches"]] == [po.BATCH_FINALIZED]
    # With nothing announced and nothing to pay, a payer with a delay is still read: a stray is never missed.
    chain.announcements.append(stray)
    assert "does not hold as open" in _delay_pass(obligations, payer_journal, chain)["stopped"]


def test_a_batch_that_waits_on_a_person_keeps_its_announcement_known_and_one_settled_wrongly_is_caught(payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations = _announced(payer_journal, chain)
    chain.on_submit = "raise_before"
    _delay_pass(obligations, payer_journal, chain, wait_seconds=0)
    chain.foreign()
    chain.on_submit = "include"
    waiting = _delay_pass(obligations, payer_journal, chain)
    # Its announcement stands and is this journal's: not a stray.
    assert "wait on a person" in waiting["stopped"] and waiting["stray_announcements"] == []
    (batch,) = payer_journal.batches()
    # Settled as landed though it did not: its announcement still stands, and no open batch holds it.
    payer_journal.settle_by_hand(batch["batch_id"], landed=True, evidence="misread")
    caught = _delay_pass(obligations, payer_journal, chain)
    assert "does not hold as open" in caught["stopped"] and len(chain.submitted) == 2
    assert [a["call_hash"] for a in caught["stray_announcements"]] == [batch["call_hash"]]


def test_more_transfers_than_a_batch_holds_are_announced_in_batches_at_the_next_nonce_each(payer_journal):
    obligations = _ledger({PAID: {"5A": 0.01, "5B": 0.02, "5C": 0.03}})
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    config = _config(payer=PAYER, payer_delay=DAY_BLOCKS, batch_size=2)
    first = _delay_pass(obligations, payer_journal, chain, config=config)
    assert [b["state"] for b in first["batches"]] == [po.BATCH_ANNOUNCED] * 2 and first["stopped"] is None
    assert _sent(chain) == [("announce", 0), ("announce", 1)] and len(chain.announcements) == 2
    assert [len(b["transfers"]) for b in first["batches"]] == [2, 1]
    chain.head += DAY_BLOCKS
    paid = _delay_pass(obligations, payer_journal, chain, config=config)
    assert [b["state"] for b in paid["batches"]] == [po.BATCH_FINALIZED] * 2
    assert _sent(chain)[2:] == [("execute", 2), ("execute", 3)] and chain.announcements == []
    assert chain.stake == 10**12 - sum(o.amount_rao for o in obligations) and payer_journal.expected_nonce() == 4


def test_the_journal_executes_only_a_batch_not_to_be_withdrawn_and_withdraws_only_one_that_is(payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    _announced(payer_journal, chain)
    (batch,) = payer_journal.batches()
    signed = po.SignedBatch(extrinsic_hash="0xaa", nonce=1, era_block=chain.head, era_period=64)
    with pytest.raises(po.PayoutError, match="to withdraw"):
        payer_journal.mark_withdrawing(batch["batch_id"], signed)
    payer_journal.withdraw(batch["batch_id"], reason="a dispute", by_person=True)
    with pytest.raises(po.PayoutError, match="to execute"):
        payer_journal.mark_executing(batch["batch_id"], signed)
    assert payer_journal.batches()[0]["state"] == po.BATCH_ANNOUNCED


def test_ledger_pay_reads_the_collectors_share_from_the_tiers_in_the_code(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from reliquary import constants

    _registry_view(monkeypatch)
    (tmp_path / "archives").mkdir()
    cli, _ = _fake_cli_chain(monkeypatch, ProxyChain(stake_rao=10**12, owners=OWNERS))
    journal = tmp_path / "journal.sqlite"
    handle = po.Journal(journal)
    handle.initialise(collector_coldkey=COLLECTOR, netuid=81, nonce=0, reason="a first journal", payer=PAYER)
    handle.close()
    args = ["pay", "--collector-coldkey", COLLECTOR, "--collector-hotkey", COLLECTOR_HOT, "--journal", str(journal),
            "--receipts", str(tmp_path / "receipts"), "--archives", str(tmp_path / "archives"),
            "--as-of", "2026-11-28T12:05:00", "--payer", PAYER]
    assert CliRunner().invoke(cli.ledger_app, args).exit_code == 0
    monkeypatch.setattr(constants, "PAYOUT_TIERS", ((0, 0.10),))
    result = CliRunner().invoke(cli.ledger_app, args)
    assert result.exit_code == 3 and "from 10% on" in result.output


def test_a_journal_of_another_account_is_not_compared_with_the_payers_announcements(journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)

    async def never(block):
        raise AssertionError("the payer's announcements say nothing of a journal another account signs")

    chain.payer_announcements = never
    receipt = _delay_pass(_ledger({PAID: {"5A": 0.01}}), journal, chain)
    assert "not by 5Payer" in receipt["stopped"] and "stray_announcements" not in receipt and chain.submitted == []


def test_a_pass_run_a_day_after_the_announcement_waits_for_the_last_blocks_of_the_delay(payer_journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    _delay_pass(obligations, payer_journal, chain)
    (standing,) = chain.announcements
    # The announcement was included a little after its pass began: a day later it is a few blocks short.
    chain.head = standing["height"] + DAY_BLOCKS - 8
    preview = _delay_pass(obligations, payer_journal, chain, execute=False)
    assert [(a["status"], a["blocks_left"]) for a in preview["announced"]] == [(po.ANNOUNCEMENT_WAITING, 8)]
    assert chain.head == standing["height"] + DAY_BLOCKS - 8      # a dry run waits for nothing
    paid = _delay_pass(obligations, payer_journal, chain)
    assert [b["state"] for b in paid["batches"]] == [po.BATCH_FINALIZED] and paid["stopped"] is None
    assert [a["status"] for a in paid["announced"]] == [po.ANNOUNCEMENT_READY]
    assert paid["batches"][0]["block_number"] >= standing["height"] + DAY_BLOCKS


def test_a_pass_does_not_wait_past_its_patience_nor_for_a_batch_that_is_not_due(payer_journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    _delay_pass(obligations, payer_journal, chain)
    (standing,) = chain.announcements
    # 51 blocks are more than the 600 s a pass waits: left for a later pass, the chain not even polled.
    chain.head = standing["height"] + DAY_BLOCKS - 51
    far = _delay_pass(obligations, payer_journal, chain)
    assert far["batches"] == [] and far["stopped"] is None and chain.head == standing["height"] + DAY_BLOCKS - 51
    # Within its patience, but the head does not get there in time: nothing is sent, nothing is stopped.
    chain.head = standing["height"] + DAY_BLOCKS - 50
    slow = _delay_pass(obligations, payer_journal, chain, wait_seconds=600.0, execute=True, stalled=True)
    assert slow["batches"] == [] and slow["stopped"] is None and _sent(chain) == [("announce", 0)]


def test_an_announcement_rejected_while_a_pass_waits_for_it_is_read_gone(payer_journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    _delay_pass(obligations, payer_journal, chain)
    (standing,) = chain.announcements
    chain.head = standing["height"] + DAY_BLOCKS - 8
    reads = []

    async def rejected_meanwhile(block):
        reads.append(block)
        return [dict(standing)] if len(reads) <= 2 else []      # the dry run's read, the pass's, then gone

    chain.payer_announcements = rejected_meanwhile
    receipt = _delay_pass(obligations, payer_journal, chain)
    assert "neither executed nor removed it" in receipt["stopped"] and _sent(chain) == [("announce", 0)]
    assert payer_journal.batches()[0]["state"] == po.BATCH_UNKNOWN and max(reads) >= standing["height"] + DAY_BLOCKS
    # What took it off the chain is then looked for from the block it was announced in.
    assert reads[-1] == standing["height"]


def test_a_pass_does_not_wait_for_the_delay_of_a_batch_that_is_not_due_yet(payer_journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    due_at = obligations[0].due_at
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    ahead = {"day": date(2026, 11, 27), "now": due_at - 86_400 + 300, "announce_lead_seconds": 86_400.0}
    _delay_pass(obligations, payer_journal, chain, **ahead)
    (standing,) = chain.announcements
    chain.head = standing["height"] + DAY_BLOCKS - 8
    early = _delay_pass(obligations, payer_journal, chain, **{**ahead, "now": due_at - 60})
    assert early["batches"] == [] and chain.head == standing["height"] + DAY_BLOCKS - 8
    assert [b["state"] for b in _delay_pass(obligations, payer_journal, chain,
                                            announce_lead_seconds=86_400.0)["batches"]] == [po.BATCH_FINALIZED]


def test_a_batch_stopped_at_its_announcement_is_neither_paid_nor_released_by_hand(payer_journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    chain.on_submit = "raise_before"
    _delay_pass(obligations, payer_journal, chain, wait_seconds=0)      # its announcement is signed, never lands
    chain.foreign()                                                     # another extrinsic takes its nonce
    chain.on_submit = "include"
    assert "wait on a person" in _delay_pass(obligations, payer_journal, chain)["stopped"]
    (batch,) = payer_journal.batches()
    assert (batch["state"], batch["stage"]) == (po.BATCH_FOREIGN, po.STAGE_ANNOUNCE)
    # An announcement pays nothing: the batch cannot be marked paid. Nor released before the chain is read.
    with pytest.raises(po.PayoutError, match="an announcement pays nothing"):
        payer_journal.settle_by_hand(batch["batch_id"], landed=True, evidence="the announcement is in block 21004")
    with pytest.raises(po.PayoutError, match="any account may execute it"):
        payer_journal.settle_by_hand(batch["batch_id"], landed=False, evidence="nothing was announced")
    assert set(_states(payer_journal, obligations).values()) == {ob.RESERVED}
    payer_journal.withdraw(batch["batch_id"], reason="nonce 0 went to a remark", by_person=True)
    assert "neither executed nor removed it" in _delay_pass(obligations, payer_journal, chain)["stopped"]
    payer_journal.settle_by_hand(batch["batch_id"], landed=False, evidence="read gone: nothing was announced")
    assert set(_states(payer_journal, obligations).values()) == {ob.DUE} and _sent(chain) == [("announce", 0)]
    assert payer_journal.expected_nonce() == 1      # the nonce the other extrinsic took


# -- an announcement another account took off the chain -------------------------------------------------------------
#
# Any account may execute an announcement once its delay has passed. A pass that finds one gone, though its
# journal neither executed nor removed it, reads the block it left the chain in.

_REVERTED = {"Err": {"Module": {"index": 7, "error": "0x09000000"}}}


def test_an_announcement_another_account_executed_is_settled_from_the_chain_and_paid_once(payer_journal):
    from reliquary.ledger import receipts

    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations = _announced(payer_journal, chain, {"5A": 0.01, "5B": 0.02})
    (batch,) = payer_journal.batches()
    theirs = chain.by_another(batch)
    left = chain.left[0][1]
    # A dry run says what an execution would settle, and writes nothing.
    preview = _delay_pass(obligations, payer_journal, chain, execute=False)
    assert preview["recovered"][0]["detail"].startswith("(would settle) ") and preview["stopped"] is None
    assert payer_journal.batches()[0]["state"] == po.BATCH_ANNOUNCED
    receipt = _delay_pass(obligations, payer_journal, chain)
    assert receipt["stopped"] is None and _sent(chain) == [("announce", 0)]     # the payer sends nothing more
    (entry,) = receipt["recovered"]
    assert (entry["state"], entry["extrinsic_hash"], entry["executed_by"]) == (po.BATCH_FINALIZED, theirs, "5Stranger")
    assert entry["block_number"] == left and entry["fee_tao_rao"] is None and entry["nonce"] is None
    assert "not by this journal" in entry["detail"] and "one per transfer" in entry["detail"]
    assert [a["status"] for a in receipt["announced"]] == [po.ANNOUNCEMENT_GONE]
    total = sum(t["amount_rao"] for t in batch["transfers"])
    assert (receipt["paid"]["transfers"], receipt["paid"]["rao"]) == (2, total)
    assert receipt["paid"]["fee_tao_rao"] == 125_000        # this journal paid its announcement, not the execution
    # It was settled before anything was planned: nothing of it is in flight any more.
    assert receipt["in_flight_rao"] == 0 and receipt["collector_stake_rao"] == 10**12 - total
    (settled,) = payer_journal.batches()
    assert (settled["state"], settled["gone_block"], settled["nonce"]) == (po.BATCH_FINALIZED, left, None)
    assert set(_states(payer_journal, obligations).values()) == {ob.RECONCILED}
    # The journal holds the other account's extrinsic as the one that paid, and none of the payer's nonces for it.
    assert payer_journal.expected_nonce() == 1 and theirs in payer_journal.known_hashes()
    assert receipts.paid_hashes(receipt) == [theirs]
    again = _delay_pass(obligations, payer_journal, chain)
    assert again["planned"]["transfers"] == 0 and again["stopped"] is None and again["recovered"] == []
    assert _sent(chain) == [("announce", 0)] and chain.stake == 10**12 - total


def test_an_execution_by_another_account_that_reverted_makes_its_obligations_due_again(payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations = _announced(payer_journal, chain)
    (batch,) = payer_journal.batches()
    chain.by_another(batch, events=[_executed(_REVERTED), _SUCCESS])
    receipt = _delay_pass(obligations, payer_journal, chain)
    (entry,) = receipt["recovered"]
    assert entry["state"] == po.BATCH_FAILED and "moved no stake" in entry["detail"] and receipt["stopped"] is None
    # The announcement is consumed: the attempt counts, and the same pass announces the obligation again, alone.
    rows = payer_journal.rows(o.obligation_id for o in obligations)
    assert [row["attempts"] for row in rows.values()] == [1] and receipt["alone"] == ["5ColdA"]
    assert [b["state"] for b in receipt["batches"]] == [po.BATCH_ANNOUNCED]
    assert _sent(chain) == [("announce", 0), ("announce", 1)] and chain.stake == 10**12
    assert receipt["paid"]["transfers"] == 0
    assert set(_states(payer_journal, obligations).values()) == {ob.RESERVED}


def test_a_rejection_by_the_collectors_coldkey_is_a_persons_no_and_nothing_is_announced_again(payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations = _announced(payer_journal, chain)
    (batch,) = payer_journal.batches()
    rejection = chain.by_another(batch, call=po.CALL_REJECT, signer=COLLECTOR, events=[_SUCCESS])
    receipt = _delay_pass(obligations, payer_journal, chain)
    assert "neither executed nor removed it" in receipt["stopped"]
    assert f"Proxy.reject_announcement signed by {COLLECTOR} (extrinsic {rejection})" in receipt["stopped"]
    assert receipt["recovered"] == [] and _sent(chain) == [("announce", 0)] and chain.stake == 10**12
    (held,) = payer_journal.batches()
    assert (held["state"], held["gone_block"]) == (po.BATCH_UNKNOWN, chain.head)
    assert set(_states(payer_journal, obligations).values()) == {ob.RESERVED}
    assert "wait on a person" in _delay_pass(obligations, payer_journal, chain)["stopped"]
    payer_journal.settle_by_hand(batch["batch_id"], landed=False, evidence="rejected by the collector's coldkey")
    assert set(_states(payer_journal, obligations).values()) == {ob.DUE}


@pytest.mark.parametrize("taken, says", [
    # The announced bytes inside another call: not the plain execution a pass settles on, even as its last
    # bytes with the proxied call's event.
    ({"call": "Utility.batch", "tail": b" and more calls"}, "none is a plain execution"),
    ({"call": "Utility.batch", "carries": "call"}, "none is a plain execution"),
    # A Proxy.proxy_announced whose bytes do not end with the announced call.
    ({"tail": b"\x01"}, "none is a plain execution"),
    # A plain execution whose events name two proxied results.
    ({"events": [_executed({"Ok": ()}), _executed({"Ok": ()}), _SUCCESS]}, "do not say whether the proxied call paid"),
    # A plain execution that says it failed, with stake moved.
    ({"events": [{"module": "SubtensorModule", "event": "StakeTransferred",
                  "attributes": [COLLECTOR, "5ColdA", COLLECTOR_HOT, 81, 81, 1]}, _executed(_REVERTED), _SUCCESS]},
     "do not say whether the proxied call paid"),
    # A Proxy.proxy_announced of it that the chain refused: it ran nothing.
    ({"events": [_FAILED]}, "none is a plain execution"),
    # A removal with the payer's key, outside this journal.
    ({"call": po.CALL_REMOVE, "signer": PAYER, "events": [_SUCCESS]}, "Proxy.remove_announcement signed by"),
    # A rejection that was itself refused took nothing off the chain.
    ({"call": po.CALL_REJECT, "signer": COLLECTOR, "events": [_FAILED]}, "none is a plain execution"),
])
def test_anything_but_one_plain_execution_waits_on_a_person(payer_journal, taken, says):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations = _announced(payer_journal, chain)
    (batch,) = payer_journal.batches()
    chain.by_another(batch, **taken)
    receipt = _delay_pass(obligations, payer_journal, chain)
    assert "neither executed nor removed it" in receipt["stopped"] and says in receipt["stopped"]
    assert receipt["recovered"] == [] and _sent(chain) == [("announce", 0)]
    (held,) = payer_journal.batches()
    assert held["state"] == po.BATCH_UNKNOWN and held["extrinsic_hash"] is None
    assert set(_states(payer_journal, obligations).values()) == {ob.RESERVED}


@pytest.mark.parametrize("first", [False, True])
@pytest.mark.parametrize("execution", [
    # A matching execution that failed, for this announcement or for another account's announcement of the
    # same bytes: alone, the first would make the obligations due again.
    {"events": [_executed(_REVERTED), _SUCCESS]},
    {"events": [_executed(_REVERTED), _SUCCESS], "delegate": "5OtherDelegate", "real": "5OtherReal"},
    # One that paid.
    {},
])
def test_a_veto_beside_a_matching_execution_in_the_same_block_waits_on_a_person(payer_journal, execution, first):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations = _announced(payer_journal, chain)
    (batch,) = payer_journal.batches()
    chain.by_another(batch, **execution)
    left = chain.left[0][1]
    # The collector's coldkey rejected the announcement in that very block, before or after the execution.
    veto = chain.in_block(left, batch, call=po.CALL_REJECT, signer=COLLECTOR, events=[_SUCCESS], first=first)
    receipt = _delay_pass(obligations, payer_journal, chain)
    assert "neither executed nor removed it" in receipt["stopped"]
    assert f"Proxy.reject_announcement signed by {COLLECTOR} (extrinsic {veto})" in receipt["stopped"]
    # Nothing is settled from the execution, nothing is announced again: the batch waits on a person.
    assert receipt["recovered"] == [] and receipt["batches"] == [] and _sent(chain) == [("announce", 0)]
    (held,) = payer_journal.batches()
    assert held["state"] == po.BATCH_UNKNOWN and held["extrinsic_hash"] is None
    assert set(_states(payer_journal, obligations).values()) == {ob.RESERVED}
    assert "wait on a person" in _delay_pass(obligations, payer_journal, chain)["stopped"]


@pytest.mark.parametrize("beside, says", [
    # A rejection the chain refused took nothing off the chain, and is a no all the same.
    ({"call": po.CALL_REJECT, "signer": COLLECTOR, "events": [_FAILED]}, "Proxy.reject_announcement signed by"),
    # A removal with the payer's key.
    ({"call": po.CALL_REMOVE, "signer": PAYER, "events": [_SUCCESS]}, "Proxy.remove_announcement signed by"),
    # The announced call inside another call, which may have run it.
    ({"call": "Utility.batch", "carries": "call", "events": [_SUCCESS]}, "Utility.batch signed by"),
    # Another extrinsic whose outcome cannot be read.
    ({"call": "Utility.batch", "carries": "call_hash", "events": []}, "Utility.batch signed by"),
])
def test_anything_beside_a_plain_execution_that_may_have_acted_waits_on_a_person(payer_journal, beside, says):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations = _announced(payer_journal, chain)
    (batch,) = payer_journal.batches()
    chain.by_another(batch)
    chain.in_block(chain.left[0][1], batch, **beside)
    receipt = _delay_pass(obligations, payer_journal, chain)
    assert says in receipt["stopped"] and "the block alone does not say" in receipt["stopped"]
    assert receipt["recovered"] == [] and payer_journal.batches()[0]["state"] == po.BATCH_UNKNOWN
    assert set(_states(payer_journal, obligations).values()) == {ob.RESERVED}


def test_an_extrinsic_that_failed_outright_beside_a_plain_execution_changes_nothing(payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations = _announced(payer_journal, chain)
    (batch,) = payer_journal.batches()
    theirs = chain.by_another(batch)
    # A second execution of it in the same block, refused as unannounced: the first one had consumed it.
    chain.in_block(chain.left[0][1], batch, signer="5Late", events=[_FAILED])
    receipt = _delay_pass(obligations, payer_journal, chain)
    (entry,) = receipt["recovered"]
    assert receipt["stopped"] is None and (entry["state"], entry["extrinsic_hash"]) == (po.BATCH_FINALIZED, theirs)
    assert set(_states(payer_journal, obligations).values()) == {ob.RECONCILED}


@pytest.mark.parametrize("names", [
    {"delegate": "5OtherDelegate"}, {"real": "5OtherReal"}, {"delegate": None, "real": None},
    {"delegate": COLLECTOR, "real": PAYER},
])
@pytest.mark.parametrize("events", [None, [_executed(_REVERTED), _SUCCESS]])
def test_the_same_bytes_executed_for_another_delegate_or_another_account_settle_nothing(payer_journal, names, events):
    """Another announcement of the same call, by another delegate or for another account, executed in the
    block this one left in: it is not this batch's execution, whatever it did."""
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations = _announced(payer_journal, chain)
    (batch,) = payer_journal.batches()
    chain.by_another(batch, events=events, moved=False, **names)
    receipt = _delay_pass(obligations, payer_journal, chain)
    assert "none is a plain execution" in receipt["stopped"] and receipt["recovered"] == []
    assert payer_journal.batches()[0]["state"] == po.BATCH_UNKNOWN and _sent(chain) == [("announce", 0)]
    assert set(_states(payer_journal, obligations).values()) == {ob.RESERVED}


def test_an_execution_settles_a_batch_only_for_a_payer_that_is_named(payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    _announced(payer_journal, chain)
    (batch,) = payer_journal.batches()
    chain.by_another(batch, delegate=None)
    left = chain.left[0][1]
    found = chain.elsewhere[left]
    # An execution whose delegate could not be decoded is nobody's, also when no payer is named.
    for payer in (None, PAYER):
        state, extrinsic, _ = po.gone_outcome(batch, left, found, payer=payer, collector_coldkey=COLLECTOR)
        assert (state, extrinsic) == (po.BATCH_UNKNOWN, None)
    found[0]["delegate"] = PAYER
    state, extrinsic, _ = po.gone_outcome(batch, left, found, payer=PAYER, collector_coldkey=COLLECTOR)
    assert state == po.BATCH_FINALIZED and extrinsic is found[0]


def test_two_executions_or_none_in_the_block_it_left_in_wait_on_a_person(payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations = _announced(payer_journal, chain)
    (batch,) = payer_journal.batches()
    chain.by_another(batch)
    left = chain.left[0][1]
    chain.elsewhere[left] = chain.elsewhere[left] * 2
    twice = _delay_pass(obligations, payer_journal, chain, execute=False)
    assert "2 extrinsics executed its call" in twice["stopped"]
    chain.elsewhere.clear()
    nothing = _delay_pass(obligations, payer_journal, chain)
    assert f"No extrinsic of block {left}" in nothing["stopped"]
    assert payer_journal.batches()[0]["state"] == po.BATCH_UNKNOWN


def test_an_execution_by_another_account_that_paid_other_destinations_stops_for_a_person(payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations = _announced(payer_journal, chain)
    (batch,) = payer_journal.batches()
    elsewhere = [{"module": "SubtensorModule", "event": "StakeTransferred",
                  "attributes": [COLLECTOR, "5ColdZ", COLLECTOR_HOT, 81, 81, 5]}, _executed({"Ok": ()}), _SUCCESS]
    theirs = chain.by_another(batch, events=elsewhere)
    receipt = _delay_pass(obligations, payer_journal, chain)
    assert "landed, not as planned" in receipt["stopped"] and receipt["landed_not_as_planned"] == [batch["batch_id"]]
    (entry,) = receipt["recovered"]
    assert (entry["state"], entry["extrinsic_hash"]) == (po.BATCH_MISMATCH, theirs)
    # Paid, as far as the journal goes: never due again, and a person checks where the stake went.
    assert set(_states(payer_journal, obligations).values()) == {ob.FINALIZED} and _sent(chain) == [("announce", 0)]
    assert "wait on a person" in _delay_pass(obligations, payer_journal, chain)["stopped"]
    payer_journal.settle_by_hand(batch["batch_id"], landed=True, evidence="5ColdZ is 5A's new coldkey")
    assert _delay_pass(obligations, payer_journal, chain)["stopped"] is None


def test_a_block_that_cannot_be_read_settles_nothing_of_a_gone_announcement(payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations = _announced(payer_journal, chain)
    (batch,) = payer_journal.batches()
    chain.by_another(batch)
    chain.unreadable_blocks = True
    receipt = _delay_pass(obligations, payer_journal, chain)
    assert "What took it off the chain could not be read" in receipt["stopped"] and receipt["recovered"] == []
    assert payer_journal.batches()[0]["state"] == po.BATCH_UNKNOWN
    assert set(_states(payer_journal, obligations).values()) == {ob.RESERVED}


def test_the_block_an_announcement_left_the_chain_in_is_found_in_few_reads():
    reads = []

    class History:
        async def payer_announcements(self, block):
            reads.append(block)
            return [{"real": COLLECTOR, "call_hash": "0xAA", "height": 100}] if 100 <= block < left else []

    def at(head, landed=100):
        reads.clear()
        return asyncio.run(po.announcement_left_at({"call_hash": "0xaa", "announced_block": landed}, History(),
                                                   head=head, collector_coldkey=COLLECTOR))

    left = 6_123
    assert at(9_000) == 6_123 and len(reads) <= 15       # 8,900 blocks, read by halves
    assert at(6_123) == 6_123                            # gone at the very block the pass read
    left = 101
    assert at(9_000) == 101                              # gone in the block after its announcement
    # Nothing to search between: the journal holds no block for it, the head is not past it, or it does not
    # stand where the journal says it landed (another collector's announcement of the same hash does not count).
    assert at(9_000, landed=None) is None and reads == []
    assert at(100) is None and reads == []
    assert at(9_000, landed=50) is None and reads == [50]
    left = 6_123
    other = asyncio.run(po.announcement_left_at({"call_hash": "0xaa", "announced_block": 100}, History(),
                                                head=9_000, collector_coldkey="5Other"))
    assert other is None


def test_an_announcement_executed_by_another_while_a_pass_waits_for_it_is_settled_and_the_pass_goes_on(payer_journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    _delay_pass(obligations, payer_journal, chain)
    (standing,) = chain.announcements
    (batch,) = payer_journal.batches()
    chain.head = standing["height"] + DAY_BLOCKS - 8
    head = chain.finalized_block

    async def executed_meanwhile():
        if chain.head >= standing["height"] + DAY_BLOCKS and not chain.left:
            chain.by_another(batch)         # another account executes it the moment it can
        return await head()

    chain.finalized_block = executed_meanwhile
    receipt = _delay_pass(obligations, payer_journal, chain)
    assert receipt["stopped"] is None and _sent(chain) == [("announce", 0)]
    assert [(a["status"], "not by this journal" in a["detail"]) for a in receipt["announced"]] == [
        (po.ANNOUNCEMENT_GONE, True)]
    assert [b["state"] for b in receipt["recovered"]] == [po.BATCH_FINALIZED] and receipt["paid"]["transfers"] == 1
    assert set(_states(payer_journal, obligations).values()) == {ob.RECONCILED}


def test_an_execution_by_another_that_landed_not_as_planned_while_a_pass_waits_stops_it(payer_journal):
    obligations = _ledger({PAID: {"5A": 0.01, "5B": 0.02}})
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    _delay_pass(obligations, payer_journal, chain, config=_config(payer=PAYER, payer_delay=DAY_BLOCKS, batch_size=1))
    first, second = payer_journal.batches()
    chain.head = max(a["height"] for a in chain.announcements) + DAY_BLOCKS - 8
    head = chain.finalized_block

    async def executed_meanwhile():
        if chain.head >= chain.announcements[0]["height"] + DAY_BLOCKS and not chain.left:
            chain.by_another(first, events=[_executed({"Ok": ()}), _SUCCESS])       # no transfer in its events
        return await head()

    chain.finalized_block = executed_meanwhile
    receipt = _delay_pass(obligations, payer_journal, chain,
                          config=_config(payer=PAYER, payer_delay=DAY_BLOCKS, batch_size=1))
    # The first batch landed, not as planned: the pass stops there, and the second is not executed.
    assert "landed, not as planned" in receipt["stopped"] and [b["state"] for b in receipt["recovered"]] == [
        po.BATCH_MISMATCH]
    assert _sent(chain) == [("announce", 0), ("announce", 1)]
    assert payer_journal.batch(second["batch_id"])["state"] == po.BATCH_ANNOUNCED


def test_an_execution_beaten_by_another_accounts_is_refused_then_settled_as_paid_by_the_next_pass(payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations = _announced(payer_journal, chain)
    (batch,) = payer_journal.batches()
    submit = chain.submit

    async def beaten(signed):
        chain.submit = submit
        chain.by_another(batch)             # theirs lands first: the chain then refuses the payer's as unannounced
        return await submit(signed)

    chain.submit = beaten
    refused = _delay_pass(obligations, payer_journal, chain)
    assert [b["state"] for b in refused["batches"]] == [po.BATCH_REFUSED] and refused["stopped"]
    assert set(_states(payer_journal, obligations).values()) == {ob.RESERVED}
    # The next pass does not try to remove an announcement that is gone: it reads what took it.
    receipt = _delay_pass(obligations, payer_journal, chain)
    assert receipt["stopped"] is None and [b["state"] for b in receipt["recovered"]] == [po.BATCH_FINALIZED]
    assert _sent(chain) == [("announce", 0), ("execute", 1)] and payer_journal.expected_nonce() == 2
    assert set(_states(payer_journal, obligations).values()) == {ob.RECONCILED}
    assert chain.stake == 10**12 - batch["transfers"][0]["amount_rao"]      # paid once


def test_the_journal_settles_on_another_accounts_execution_only_an_announced_batch_with_nothing_in_flight(
        payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations = _announced(payer_journal, chain)
    (batch,) = payer_journal.batches()
    where = po.Inclusion(block_number=30_000, block_hash="0x30", success=True, events=())
    for state in (po.BATCH_UNKNOWN, po.BATCH_WITHDRAWN, po.BATCH_EXPIRED, po.BATCH_ANNOUNCED):
        with pytest.raises(po.PayoutError, match="paid or failed"):
            payer_journal.settle_elsewhere(batch["batch_id"], state, where, extrinsic_hash="0xab", detail="read")
    with pytest.raises(po.PayoutError, match="has no hash"):
        payer_journal.settle_elsewhere(batch["batch_id"], po.BATCH_FINALIZED, where, extrinsic_hash="", detail="read")
    with pytest.raises(po.PayoutError, match="not an announced batch"):
        payer_journal.settle_elsewhere("no-such-batch", po.BATCH_FINALIZED, where, extrinsic_hash="0xab",
                                       detail="read")
    # Its own execution is in flight: the chain says what that one did, first.
    chain.on_submit = "raise_before"
    _delay_pass(obligations, payer_journal, chain, wait_seconds=0)
    assert payer_journal.batches()[0]["state"] == po.BATCH_SUBMITTED
    with pytest.raises(po.PayoutError, match="nothing in flight"):
        payer_journal.settle_elsewhere(batch["batch_id"], po.BATCH_FINALIZED, where, extrinsic_hash="0xab",
                                       detail="read")
    assert set(_states(payer_journal, obligations).values()) == {ob.SUBMITTED}


# -- an announced batch is executed only once the public index lists its announcement ---------------------------------


def _buckets(monkeypatch):
    """Like ``_published``, with one store per bucket name: (the stores, the arguments each client was
    opened with)."""
    from contextlib import asynccontextmanager

    from reliquary.infrastructure import storage

    stores: dict[str, _Bucket] = {}
    opened: list[dict] = []

    class _Named:
        async def get_object(self, Bucket, Key):
            return await stores.setdefault(Bucket, _Bucket()).get_object(Bucket, Key)

        async def put_object(self, Bucket, Key, Body, **conditions):
            return await stores.setdefault(Bucket, _Bucket()).put_object(Bucket, Key, Body, **conditions)

    @asynccontextmanager
    async def client(**kwargs):
        opened.append(kwargs)
        yield _Named()

    monkeypatch.setattr(storage, "get_s3_client", client)
    return stores, opened


def _view(chain, *, fail=None):
    """What a publisher reads of the chain before it writes a receipt: the finalized head, and the
    announcements the payer holds there. ``view.calls``: the receipts it was asked for."""
    calls = []

    async def view(receipt):
        calls.append((receipt.get("payer"), receipt.get("collector_coldkey")))
        if fail is not None:
            raise fail
        head = await chain.finalized_block()
        return head, await chain.payer_announcements(head)

    view.calls = calls
    return view


def _fixed_view(head, standing):
    async def view(receipt):
        return head, standing

    return view


def test_the_grace_of_a_publication_is_the_one_the_announcement_watch_gives_it():
    from reliquary.ledger import watch

    assert po.PUBLICATION_GRACE_BLOCKS == watch.GRACE_BLOCKS == 600
    assert po.PUBLICATION_GRACE_BLOCKS < po.PAYER_DELAY_BLOCKS


def test_an_announced_batch_is_not_executed_while_the_public_index_was_not_read(payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations = _announced(payer_journal, chain)
    (batch,) = payer_journal.batches()
    call_hash, block = po.announcement_key(batch)
    receipt = _delay_pass(obligations, payer_journal, chain, published_announcements=None)
    (item,) = receipt["announced"]
    assert item["status"] == po.ANNOUNCEMENT_READY and item["published"] is None
    assert receipt["unpublished_announcements"] is None
    assert "the published index does not show the announcement" in receipt["stopped"]
    assert f"batch {batch['batch_id']} (call {call_hash}, announced in block {block})" in receipt["stopped"]
    assert f"listed within {po.PUBLICATION_GRACE_BLOCKS} blocks of its block" in receipt["stopped"]
    # Nothing was signed for it, and nothing says it is late: it stands, its obligations reserved.
    assert receipt["batches"] == [] and _sent(chain) == [("announce", 0)] and len(chain.announcements) == 1
    (kept,) = payer_journal.batches()
    assert kept["state"] == po.BATCH_ANNOUNCED and not kept["withdraw"] and payer_journal.expected_nonce() == 1
    assert set(_states(payer_journal, obligations).values()) == {ob.RESERVED}
    # One block short of its delay, it is not waited for either.
    (standing,) = chain.announcements
    chain.head = head = standing["height"] + DAY_BLOCKS - 1
    short = _delay_pass(obligations, payer_journal, chain, published_announcements=None)
    assert short["stopped"] is None and short["batches"] == [] and chain.head == head
    # Listed in time, the next pass waits for that block and executes it.
    paid = _delay_pass(obligations, payer_journal, chain, published_announcements={(call_hash, block)})
    assert paid["stopped"] is None and paid["announced"][0]["published"] is True and chain.head > head
    assert paid["unpublished_announcements"] == [] and [b["state"] for b in paid["batches"]] == [po.BATCH_FINALIZED]
    assert _sent(chain) == [("announce", 0), ("execute", 1)]
    assert set(_states(payer_journal, obligations).values()) == {ob.RECONCILED}


@pytest.mark.parametrize("listed", ["nothing", "another block", "another call"])
def test_an_announcement_the_index_does_not_show_listed_in_time_is_removed_and_never_executed(payer_journal, listed):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations = _announced(payer_journal, chain)          # past its delay: anyone holding its call executes it
    (batch,) = payer_journal.batches()
    call_hash, block = po.announcement_key(batch)
    index = {"nothing": set(), "another block": {(call_hash, block + 1)},
             "another call": {("0x" + "ab" * 32, block)}}[listed]
    # A dry run says what the pass would do, and writes nothing.
    preview = _delay_pass(obligations, payer_journal, chain, execute=False, published_announcements=index)
    assert preview["announced"][0]["status"] == po.ANNOUNCEMENT_WITHDRAW and _sent(chain) == [("announce", 0)]
    assert not payer_journal.batches()[0]["withdraw"]
    receipt = _delay_pass(obligations, payer_journal, chain, published_announcements=index)
    (item,) = receipt["announced"]
    assert item["status"] == po.ANNOUNCEMENT_WITHDRAW and item["published"] is False
    assert (f"the public index does not show its announcement (block {block}) listed within "
            f"{po.PUBLICATION_GRACE_BLOCKS} blocks") in item["detail"]
    assert receipt["unpublished_announcements"] == [batch["batch_id"]]
    # The announcement is removed, and the batch never executed: nothing left the collector's stake.
    assert _sent(chain) == [("announce", 0), ("withdraw", 1)] and chain.announcements == []
    assert [(b["batch_id"], b["state"]) for b in receipt["batches"]] == [(batch["batch_id"], po.BATCH_WITHDRAWN)]
    assert receipt["stopped"] is None and chain.stake == 10**12 and receipt["paid"]["rao"] == 0
    (withdrawn,) = payer_journal.batches()
    assert withdrawn["state"] == po.BATCH_WITHDRAWN and "what it pays was not public while it stood" in withdrawn["withdraw"]
    # Its obligations are due again only now that the removal is final; the next pass announces them again.
    assert set(_states(payer_journal, obligations).values()) == {ob.DUE}
    again = _delay_pass(obligations, payer_journal, chain)
    assert _sent(chain)[2:] == [("announce", 2)] and [b["state"] for b in again["batches"]] == [po.BATCH_ANNOUNCED]
    assert set(_states(payer_journal, obligations).values()) == {ob.RESERVED}


def test_obligations_of_a_late_announcement_stay_reserved_until_its_removal_is_final(payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations = _announced(payer_journal, chain)
    chain.on_submit = "reject"                      # the pool refuses the removal
    refused = _delay_pass(obligations, payer_journal, chain, published_announcements=set())
    assert _sent(chain) == [("announce", 0), ("withdraw", 1)] and len(chain.announcements) == 1
    assert refused["stopped"] is not None and chain.stake == 10**12
    # Still on the chain: the batch stays reserved, marked to be removed, and nothing is announced in its place.
    (kept,) = payer_journal.batches()
    assert kept["state"] == po.BATCH_ANNOUNCED and kept["withdraw"]
    assert set(_states(payer_journal, obligations).values()) == {ob.RESERVED}
    chain.on_submit = "include"
    # The mark stays whatever the index says afterwards: the next pass removes it, and only then are they due.
    removed = _delay_pass(obligations, payer_journal, chain)
    assert [b["state"] for b in removed["batches"]] == [po.BATCH_WITHDRAWN] and chain.announcements == []
    assert [kind for kind, _ in _sent(chain)] == ["announce", "withdraw", "withdraw"]
    assert set(_states(payer_journal, obligations).values()) == {ob.DUE}


def test_a_pass_removes_late_and_withdrawn_announcements_then_announces_what_is_due(payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    config = _config(payer=PAYER, payer_delay=DAY_BLOCKS, batch_size=1)
    everything = _ledger({PAID: {"5A": 0.01, "5B": 0.02, "5C": 0.03}})
    first = [o for o in everything if o.hotkey != "5C"]
    announced = _delay_pass(first, payer_journal, chain, config=config)
    late, removed = [b["batch_id"] for b in announced["batches"]]
    chain.head += DAY_BLOCKS
    payer_journal.withdraw(removed, reason="a wrong destination", by_person=True)
    receipt = _delay_pass(everything, payer_journal, chain, config=config, published_announcements=set())
    # Neither is executed: the one no receipt listed in time and the one a person withdrew are both removed,
    # and what became due is announced, in a batch of its own.
    assert _sent(chain) == [("announce", 0), ("announce", 1), ("withdraw", 2), ("withdraw", 3), ("announce", 4)]
    assert [(b["batch_id"], b["state"]) for b in receipt["batches"]][:2] == [
        (late, po.BATCH_WITHDRAWN), (removed, po.BATCH_WITHDRAWN)]
    assert receipt["batches"][2]["state"] == po.BATCH_ANNOUNCED and receipt["stopped"] is None
    assert receipt["planned"]["transfers"] == 1 and len(chain.announcements) == 1 and chain.stake == 10**12
    reasons = {b["batch_id"]: b["withdraw"] for b in payer_journal.batches()}
    assert reasons[removed] == "a wrong destination" and "listed within 600 blocks" in reasons[late]


def test_an_unlisted_announcement_is_left_alone_for_600_blocks_then_removed(payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations = _announced(payer_journal, chain)
    (batch,) = payer_journal.batches()
    (standing,) = chain.announcements
    chain.head = head = standing["height"] + po.PUBLICATION_GRACE_BLOCKS - 1
    receipt = _delay_pass(obligations, payer_journal, chain, published_announcements=set())
    # One block short: its receipt can still be published in time. It is not removed, and does not stop a pass.
    assert receipt["stopped"] is None and receipt["batches"] == [] and chain.head == head
    (item,) = receipt["announced"]
    assert item["status"] == po.ANNOUNCEMENT_WAITING and item["published"] is False
    assert receipt["unpublished_announcements"] == [batch["batch_id"]] and _sent(chain) == [("announce", 0)]
    assert not payer_journal.batches()[0]["withdraw"]
    chain.head += 1
    removed = _delay_pass(obligations, payer_journal, chain, published_announcements=set())
    assert removed["announced"][0]["status"] == po.ANNOUNCEMENT_WITHDRAW
    assert f"at finalized block {head + 1} it is {po.PUBLICATION_GRACE_BLOCKS} blocks old" in removed["announced"][0]["detail"]
    assert _sent(chain) == [("announce", 0), ("withdraw", 1)] and chain.announcements == []


def test_a_standing_announcement_no_receipt_lists_gets_one_rebuilt_from_the_journal_while_it_is_young(
        tmp_path, monkeypatch, payer_journal):
    from reliquary.ledger import receipts as rc
    from reliquary.ledger.verify import check_receipt

    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    # The pass that announced the batch stopped between the announcement's inclusion and its receipt: the
    # journal holds it as announced, and no receipt was written.
    obligations = _announced(payer_journal, chain, {"5A": 0.01, "5B": 0.02})
    (batch,) = payer_journal.batches()
    (standing,) = chain.announcements
    key = po.announcement_key(batch)
    assert key == (standing["call_hash"], standing["height"])
    young = standing["height"] + po.PUBLICATION_GRACE_BLOCKS - 1
    folder = tmp_path / "receipts"
    # Listed already: nothing is rebuilt. Nor once it has stood 600 blocks: its transfers stay unpublished.
    assert po.rebuild_announcement_receipts(payer_journal, folder, published={key}, head=young) == []
    assert po.rebuild_announcement_receipts(payer_journal, folder, published=set(), head=young + 1) == []
    assert not folder.exists()
    (path,) = po.rebuild_announcement_receipts(payer_journal, folder, published=set(), head=young)
    assert path.name == f"payout-{PASS_DAY.isoformat()}-announcement-{batch['batch_id']}.json"
    receipt = json.loads(path.read_text())
    assert (receipt["schema"], receipt["mode"], receipt["pass_day"]) == (
        po.PAYOUT_RECEIPT_SCHEMA, po.MODE_EXECUTE, PASS_DAY.isoformat())
    assert receipt["rebuilt_from_journal"] is True and receipt["as_of"] == batch["created_at"]
    assert (receipt["collector_coldkey"], receipt["netuid"], receipt["payer"]) == (COLLECTOR, 81, PAYER)
    (listed,) = receipt["unreported"]
    said = listed["announcement"]
    # The hash, the height, the delay and the transfers: what anyone needs to read it on the chain.
    assert (listed["batch_id"], listed["state"]) == (batch["batch_id"], po.BATCH_ANNOUNCED)
    assert (said["call_hash"], said["announced_block"], said["delay"]) == (
        standing["call_hash"], standing["height"], DAY_BLOCKS)
    assert said["executable_from_block"] == standing["height"] + DAY_BLOCKS
    assert listed["transfers"] == batch["transfers"] and len(listed["transfers"]) == 2
    assert [(e["stage"], e["outcome"], e["block_number"]) for e in said["extrinsics"]] == [
        ("announce", "landed", standing["height"])]
    # It pays nothing and settles nothing: no batch is marked as reported by it.
    assert receipt["paid"]["rao"] == 0 and receipt["reported_batch_ids"] == [] and receipt["stopped"] is None
    # Written once, and the same whatever happened to the batch since: only what the announcement settled.
    before = path.read_bytes()
    # An execution the chain refused since: the batch still stands, marked to be removed, one extrinsic more.
    chain.on_execute = "refuse"
    _delay_pass(obligations, payer_journal, chain)
    (kept,) = payer_journal.announced()
    assert kept["withdraw"] and [e["stage"] for e in kept["history"]] == ["announce", "execute"]
    assert po.rebuild_announcement_receipts(payer_journal, folder, published=set(), head=young) == [path]
    assert path.read_bytes() == before
    path.unlink()
    assert po.rebuild_announcement_receipts(payer_journal, folder, published=set(), head=young) == [path]
    assert path.read_bytes() == before
    # Published while it is that young, the index lists the announcement with the block the publisher read,
    # and the receipt checks out against its line.
    bucket = _published(monkeypatch)
    chain.head = young
    assert [r["action"] for r in asyncio.run(rc.publish([path], execute=True, view=_view(chain)))] == ["written"]
    (entry,) = json.loads(bucket.objects[rc.INDEX_KEY][0])["receipts"]
    assert entry["announced_batches"] == [{"call_hash": key[0], "announced_block": key[1], "listed_block": young}]
    assert entry["paid_batches"] == [] and asyncio.run(rc.published_announcements()) == {key}
    assert check_receipt(receipt, entry) == []


def test_only_a_batch_whose_announcement_stands_gets_a_rebuilt_receipt(tmp_path, payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations = _announced(payer_journal, chain)
    paid = _delay_pass(obligations, payer_journal, chain)
    assert [b["state"] for b in paid["batches"]] == [po.BATCH_FINALIZED]
    assert po.rebuild_announcement_receipts(payer_journal, tmp_path / "r", published=set(), head=0) == []
    # One being announced is not known to stand yet: the pass that settles it lists it.
    chain.on_submit = "raise_before"
    _delay_pass(_ledger({PAID: {"5B": 0.02}}), payer_journal, chain, wait_seconds=0)
    assert payer_journal.batches()[-1]["state"] == po.BATCH_ANNOUNCING
    assert po.rebuild_announcement_receipts(payer_journal, tmp_path / "r", published=set(), head=0) == []
    assert not (tmp_path / "r").exists()


def test_the_index_lists_the_announcements_its_receipts_show_and_the_block_each_was_listed_at(tmp_path, monkeypatch,
                                                                                             payer_journal):
    from reliquary.ledger import receipts as rc

    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations = _ledger({PAID: {"5A": 0.01}})
    announced = _delay_pass(obligations, payer_journal, chain)
    (batch,) = payer_journal.batches()
    key = po.announcement_key(batch)
    assert rc.announced_batches(announced) == [{"call_hash": key[0], "announced_block": key[1]}]
    assert rc.shown_calls(announced) == {key[0]}
    _published(monkeypatch)
    assert asyncio.run(rc.published_announcements()) == set()           # no index yet
    asyncio.run(rc.publish([po.write_receipt(announced, tmp_path / "r")], execute=True, view=_view(chain)))
    assert asyncio.run(rc.published_announcements()) == {key}
    # A receipt that lists the batch only as standing (``announced``) names no announcement of its own; it
    # shows that call's transfers all the same.
    waiting = _delay_pass(obligations, payer_journal, chain)
    assert waiting["announced"] and rc.announced_batches(waiting) == [] and rc.shown_calls(waiting) == {key[0]}
    assert waiting["announced"][0]["transfers"] == batch["transfers"]
    # A line written before the index listed announcements, and entries that are not one, list none.
    assert rc.index_announcements({"receipts": [{"key": "k", "paid_batches": ["0x01"]}]}) == set()
    assert rc.index_announcements({"receipts": [{"announced_batches": [
        {"call_hash": "0xAB", "announced_block": 7}, {"call_hash": 1, "announced_block": 2},
        {"call_hash": "0xcd", "announced_block": True}, {"call_hash": "0xef"}, "0xab"]}]}) == {("0xab", 7)}
    assert rc.announced_batches({"batches": [{"batch_id": "b", "announcement": {"call_hash": "0xAB",
                                                                               "announced_block": None}}]}) == []
    # Such a batch, announced in a block not known yet, still shows its call.
    assert rc.shown_calls({"batches": [{"batch_id": "b", "announcement": {"call_hash": "0xAB"}}, {"batch_id": "c"}],
                           "announced": [{"announcement": {"call_hash": "0xCD"}}, {"announcement": None}, "x"],
                           "recovered": [{"batch_id": "d", "announcement": {"call_hash": 7}}]}) == {"0xab", "0xcd"}

    # Listed in time: by a line whose block is less than 600 after the announcement's, and not before it.
    call = "0x" + "AB" * 32

    def line(key="k", **listed_at):
        return {"receipts": [{"key": key, "announced_batches": [
            {"call_hash": call, "announced_block": 7, **listed_at}]}]}

    assert rc.listed_in_time(line(listed_block=7)) == rc.listed_in_time(line(listed_block=606)) == {(call.lower(), 7)}
    for late in ({}, {"listed_block": None}, {"listed_block": 607}, {"listed_block": 6}, {"listed_block": True},
                 {"listed_block": "8"}, {"listed_block": 8.0}):
        assert rc.listed_in_time(line(**late)) == set(), late
        assert rc.index_announcements(line(**late)) == {(call.lower(), 7)}
    both = {"receipts": line("k1", listed_block=900)["receipts"] + line("k2", listed_block=8)["receipts"]}
    assert rc.listed_in_time(both) == {(call.lower(), 7)}
    assert rc.listed_in_time(line(listed_block=12), grace=5) == set()
    assert rc.listed_in_time({"receipts": [{"key": "k"}, {"announced_batches": ["0xab", {"call_hash": 1}]}]}) == set()


def test_a_receipt_is_published_while_its_announcement_is_young_and_held_once_it_is_not(tmp_path, monkeypatch,
                                                                                         payer_journal):
    from reliquary.ledger import receipts as rc

    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    announced = _delay_pass(_ledger({PAID: {"5A": 0.01}}), payer_journal, chain)
    (standing,) = chain.announcements
    key = (standing["call_hash"], standing["height"])
    path = po.write_receipt(announced, tmp_path / "r")
    bucket = _published(monkeypatch)
    view = _view(chain)

    def publish(**kwargs):
        (result,) = asyncio.run(rc.publish([path], execute=True, **kwargs))
        return result

    # 600 blocks after it landed, and still on the chain: its transfers are not published.
    chain.head = standing["height"] + po.PUBLICATION_GRACE_BLOCKS
    held = publish(view=view)
    assert held["action"] == "held" and held["key"].endswith(path.name)
    assert (f"announcement {key[0]} (block {key[1]}) still stands at finalized block {chain.head}, 600 blocks "
            "after it landed, and no published receipt lists it") in held["detail"]
    # Nor when the chain is not read, or cannot be.
    unread = publish()
    assert unread["action"] == "held" and "the chain was not read" in unread["detail"]
    failed = publish(view=_view(chain, fail=RuntimeError("no node")))
    assert failed["action"] == "held" and "the chain could not be read: no node" in failed["detail"]
    assert bucket.objects == {} and view.calls == [(PAYER, COLLECTOR)]
    # A dry run reads no chain and says what it would write.
    (dry,) = asyncio.run(rc.publish([path], view=_view(chain, fail=AssertionError("read"))))
    assert dry["action"] == "would_write"
    # One block earlier it is written, and its line keeps the head read once the receipt and the line were
    # in the bucket: the chain is read once before the write, once after.
    chain.head -= 1
    written = publish(view=view)
    assert (written["action"], written["proof"], written["listed_block"]) == ("written", "in_time", chain.head)
    (entry,) = json.loads(bucket.objects[rc.INDEX_KEY][0])["receipts"]
    assert entry["announced_batches"] == [{"call_hash": key[0], "announced_block": key[1],
                                           "listed_block": chain.head}]
    assert asyncio.run(rc.published_announcements()) == {key} and len(view.calls) == 3
    # Public and proved, it is never held, and the chain is not read for it again.
    chain.head += DAY_BLOCKS
    assert publish(view=view)["action"] == "already_published" and publish()["action"] == "already_published"
    assert len(view.calls) == 3 and len(json.loads(bucket.objects[rc.INDEX_KEY][0])["receipts"]) == 1


def test_a_receipt_whose_bytes_are_public_is_listed_again_and_never_held(tmp_path, monkeypatch, payer_journal):
    from reliquary.ledger import receipts as rc

    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    config = _config(payer=PAYER, payer_delay=DAY_BLOCKS, batch_size=1)
    everything = _ledger({PAID: {"5A": 0.01, "5B": 0.02}})
    announced = _delay_pass([o for o in everything if o.hotkey == "5A"], payer_journal, chain, config=config)
    (standing,) = chain.announcements
    key = (standing["call_hash"], standing["height"])
    first = po.write_receipt(announced, tmp_path / "r")
    bucket = _published(monkeypatch)
    view = _view(chain)
    assert [r["action"] for r in asyncio.run(rc.publish([first], execute=True, view=view))] == ["written"]
    # The publisher died between the receipt and its index line; the next one runs hours later, the
    # announcement still on the chain. The receipt is public and stays so: it is listed, with a proof read
    # now, which does not show it listed in time. Its announcement is then removed by a pass, though its
    # transfers were public in time: nothing but the index says when.
    del bucket.objects[rc.INDEX_KEY]
    chain.head = standing["height"] + 3_000
    later = _delay_pass(everything, payer_journal, chain, config=config, now=NOW + 1)
    second = po.write_receipt(later, tmp_path / "r")
    (_, young) = chain.announcements
    assert rc.shown_calls(later) == {key[0], young["call_hash"]}
    results = asyncio.run(rc.publish([first, second], execute=True, view=view))
    # The second one shows that call's transfers too. They are public already: it is not held either.
    assert [r["action"] for r in results] == ["already_published", "written"]
    assert [(r["proof"], r["listed_block"]) for r in results] == [("late", chain.head), ("in_time", chain.head)]
    lines = {e["key"].rsplit("/", 1)[1]: e["announced_batches"]
             for e in json.loads(bucket.objects[rc.INDEX_KEY][0])["receipts"]}
    assert lines == {
        first.name: [{"call_hash": key[0], "announced_block": key[1], "listed_block": chain.head}],
        second.name: [{"call_hash": young["call_hash"], "announced_block": young["height"],
                       "listed_block": chain.head}]}
    assert asyncio.run(rc.published_announcements()) == {(young["call_hash"], young["height"])}
    # Read for the first call's receipt and its proof, then for the second receipt and once for both proofs.
    assert len(view.calls) == 4
    # Alone, with no line for the first, the second is held: nothing shows those transfers public.
    del bucket.objects[rc.INDEX_KEY]
    del bucket.objects[rc.receipt_key(later, second.name)]
    (held,) = asyncio.run(rc.publish([second], execute=True, view=view))
    assert held["action"] == "held" and key[0] in held["detail"] and rc.INDEX_KEY not in bucket.objects


def _one_announced(journal, chain, tmp_path):
    """One obligation, announced by a pass whose receipt is written: (the announcement as (call hash, block),
    the receipt's path, the obligations)."""
    obligations = _ledger({PAID: {"5A": 0.01}})
    announced = _delay_pass(obligations, journal, chain)
    (standing,) = chain.announcements
    return (standing["call_hash"], standing["height"]), po.write_receipt(announced, tmp_path / "r"), obligations


def _proofs(bucket):
    """What the published index lists for each receipt, by file name: its announcements, each with its proof."""
    from reliquary.ledger import receipts as rc

    return {entry["key"].rsplit("/", 1)[1]: entry["announced_batches"]
            for entry in json.loads(bucket.objects[rc.INDEX_KEY][0])["receipts"]}


def test_a_proof_is_a_block_not_before_the_announcement_and_is_written_once():
    from reliquary.ledger import receipts as rc

    def index(**listed_at):
        return {"schema": rc.INDEX_SCHEMA, "receipts": [
            {"key": "k", "announced_batches": [{"call_hash": "0xab", "announced_block": 7, **listed_at}]},
            {"key": "other", "announced_batches": [{"call_hash": "0xcd", "announced_block": 9, "listed_block": None}]}]}

    # A proof, in time or late, is kept whatever is read afterwards.
    for held in ({"listed_block": 7}, {"listed_block": 8}, {"listed_block": 5_000}):
        assert rc.proven(index(**held)["receipts"][0]["announced_batches"][0])
        assert rc.unproven(index(**held), "k") == []
        assert rc.prove_index(index(**held), {("k", "0xab", 7): 40}) == (index(**held), [])
    # No block, a block before the announcement's own, or anything that is not a block: no proof.
    for none in ({}, {"listed_block": None}, {"listed_block": 6}, {"listed_block": True}, {"listed_block": "8"},
                 {"listed_block": 8.0}):
        assert not rc.proven(index(**none)["receipts"][0]["announced_batches"][0])
        assert rc.unproven(index(**none), "k") == [{"call_hash": "0xab", "announced_block": 7, **none}]
        proved, written = rc.prove_index(index(**none), {("k", "0xab", 7): 40})
        assert proved == index(listed_block=40)
        assert written == [{"key": "k", "call_hash": "0xab", "announced_block": 7, "listed_block": 40}]
        # A node behind the announcement proves nothing.
        assert rc.prove_index(index(**none), {("k", "0xab", 7): 6}) == (index(**none), [])
        # A head given for another line, another call or another block of the same line proves nothing here.
        for other in (("other", "0xab", 7), ("k", "0xcd", 7), ("k", "0xab", 9), ("missing", "0xab", 7)):
            assert rc.prove_index(index(**none), {other: 40}) == (index(**none), [])
    # Two announcements in one line, a head for one of them: the other keeps no proof.
    two = {"receipts": [{"key": "k", "announced_batches": [
        {"call_hash": "0xab", "announced_block": 7, "listed_block": None},
        {"call_hash": "0xef", "announced_block": 8, "listed_block": None}]}]}
    proved, written = rc.prove_index(two, {("k", "0xab", 7): 40})
    assert [line["listed_block"] for line in proved["receipts"][0]["announced_batches"]] == [40, None]
    assert written == [{"key": "k", "call_hash": "0xab", "announced_block": 7, "listed_block": 40}]
    # Only the lines named, and only announcements a line really lists.
    assert rc.unproven(index(), "missing") == []
    odd = {"receipts": [{"key": "k", "announced_batches": ["0xab", {"call_hash": 1, "announced_block": 7},
                                                            {"call_hash": "0xab", "announced_block": "7"}]},
                        {"key": "bare"}]}
    assert rc.unproven(odd, "k") == rc.unproven(odd, "bare") == []
    assert rc.prove_index(odd, {("k", "0xab", 7): 40, ("bare", "0xab", 7): 40}) == (odd, [])
    assert rc.prove_index({"receipts": [{"key": ["k"], "announced_batches": [
        {"call_hash": "0xab", "announced_block": 7}]}]}, {("k", "0xab", 7): 40})[1] == []


def test_a_receipt_written_at_599_blocks_and_public_at_600_is_not_in_time_and_its_announcement_is_removed(
        tmp_path, monkeypatch, payer_journal):
    from reliquary.ledger import receipts as rc

    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    key, path, obligations = _one_announced(payer_journal, chain, tmp_path)
    bucket = _published(monkeypatch)
    view = _view(chain)
    # The head read before the receipt is written is one block short of the bound. By the time the receipt
    # is in the bucket, the chain has reached it.
    chain.head = key[1] + po.PUBLICATION_GRACE_BLOCKS - 1

    def a_block_later(stored):
        if stored != rc.INDEX_KEY:
            chain.head += 1

    bucket.after_put = a_block_later
    (result,) = asyncio.run(rc.publish([path], execute=True, view=view))
    assert (result["action"], result["proof"], result["listed_block"]) == ("written", "late", key[1] + 600)
    assert (f"announcement {key[0]} (block {key[1]}) was listed at finalized block {key[1] + 600}, 600 blocks "
            "after it landed: not within 600 blocks. It is never executed: a pass removes it") == result["detail"]
    # The receipt is public, and its line holds the block read after it was, not the one read before.
    assert rc.receipt_key(json.loads(path.read_text()), path.name) in bucket.objects
    assert _proofs(bucket) == {path.name: [{"call_hash": key[0], "announced_block": key[1],
                                            "listed_block": key[1] + 600}]}
    assert asyncio.run(rc.published_announcements()) == set() and len(view.calls) == 2
    # Published again, the late proof stays: no later reading replaces it.
    (again,) = asyncio.run(rc.publish([path], execute=True, view=view))
    assert again["action"] == "already_published" and "proof" not in again and len(view.calls) == 2
    # A pass never executes it: past its delay and due, it is removed.
    chain.head = key[1] + DAY_BLOCKS
    receipt = _delay_pass(obligations, payer_journal, chain,
                          published_announcements=asyncio.run(rc.published_announcements()))
    assert _sent(chain) == [("announce", 0), ("withdraw", 1)] and chain.stake == 10**12
    assert [b["state"] for b in receipt["batches"]] == [po.BATCH_WITHDRAWN] and chain.announcements == []


@pytest.mark.parametrize(("age", "proof"), [(po.PUBLICATION_GRACE_BLOCKS - 1, "in_time"),
                                            (po.PUBLICATION_GRACE_BLOCKS, "late")])
def test_a_line_whose_proof_could_not_be_read_makes_nothing_executable_until_a_later_call_reads_it(
        tmp_path, monkeypatch, payer_journal, age, proof):
    from reliquary.ledger import receipts as rc

    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    key, path, obligations = _one_announced(payer_journal, chain, tmp_path)
    bucket = _published(monkeypatch)
    chain.head = key[1] + 10
    reads = []

    async def once(receipt):
        reads.append(chain.head)
        if len(reads) > 1:
            raise RuntimeError("the node went away")
        return chain.head, await chain.payer_announcements(chain.head)

    # The chain was read before the receipt was written, and could not be read after.
    (result,) = asyncio.run(rc.publish([path], execute=True, view=once))
    assert (result["action"], result["proof"]) == ("written", "missing") and "listed_block" not in result
    assert result["detail"] == ("the chain could not be read: the node went away: its announcements are listed "
                                "with no proof")
    unproved = {path.name: [{"call_hash": key[0], "announced_block": key[1], "listed_block": None}]}
    assert _proofs(bucket) == unproved and asyncio.run(rc.published_announcements()) == set() and len(reads) == 2
    # With no chain to read, the same.
    (again,) = asyncio.run(rc.publish([path], execute=True))
    assert (again["action"], again["proof"]) == ("already_published", "missing")
    assert "the chain was not read" in again["detail"] and _proofs(bucket) == unproved
    # Past its delay and due, a pass does not execute a batch whose line holds no proof.
    assert rc.index_announcements(json.loads(bucket.objects[rc.INDEX_KEY][0])) == {key}
    # A later call reads the head, the receipt and its line being public, and writes it: in time only while
    # the announcement is that young.
    view = _view(chain)
    chain.head = key[1] + age
    (later,) = asyncio.run(rc.publish([path], execute=True, view=view))
    assert (later["action"], later["proof"], later["listed_block"]) == ("already_published", proof, chain.head)
    assert _proofs(bucket) == {path.name: [{"call_hash": key[0], "announced_block": key[1],
                                            "listed_block": chain.head}]}
    assert asyncio.run(rc.published_announcements()) == ({key} if proof == "in_time" else set())
    assert view.calls == [(PAYER, COLLECTOR)]
    chain.head = key[1] + DAY_BLOCKS
    _delay_pass(obligations, payer_journal, chain, published_announcements=asyncio.run(rc.published_announcements()))
    assert _sent(chain) == [("announce", 0), ("execute" if proof == "in_time" else "withdraw", 1)]


@pytest.mark.parametrize("blocks_meanwhile", [0, 10])
def test_each_receipt_of_one_call_is_judged_at_a_head_read_for_it(tmp_path, monkeypatch, payer_journal,
                                                                    blocks_meanwhile):
    from reliquary.ledger import receipts as rc

    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    _, _, (_, older), (_, younger) = _two_announced(payer_journal, chain)
    assert younger[1] - older[1] == 3
    # Two standing announcements no receipt lists, the older 599 blocks old: each gets a receipt of its own.
    chain.head = older[1] + po.PUBLICATION_GRACE_BLOCKS - 1
    first, second = sorted(po.rebuild_announcement_receipts(payer_journal, tmp_path / "r", published=set(),
                                                            head=chain.head))
    bucket = _published(monkeypatch)
    view = _view(chain)
    written = []

    def meanwhile(stored):
        if stored != rc.INDEX_KEY:
            written.append(stored)
            if len(written) == 1:
                chain.head += blocks_meanwhile

    bucket.after_put = meanwhile
    results = asyncio.run(rc.publish([first, second], execute=True, view=view))
    head = older[1] + 599 + blocks_meanwhile
    if not blocks_meanwhile:
        # The chain did not move: both are written, and both lines hold the head read once they were public.
        assert [(r["action"], r["proof"], r["listed_block"]) for r in results] == [("written", "in_time", head)] * 2
        assert asyncio.run(rc.published_announcements()) == {older, younger}
    else:
        # Ten blocks passed while the first was written. The second is judged at the head read for it, where
        # its announcement is 600 blocks old or more: it is held. The first is public, its proof read late.
        assert [r["action"] for r in results] == ["written", "held"]
        assert (results[0]["proof"], results[0]["listed_block"]) == ("late", head)
        assert f"still stands at finalized block {head}" in results[1]["detail"]
        assert len(written) == 1 and list(_proofs(bucket)) == [first.name]
        assert asyncio.run(rc.published_announcements()) == set()
    # One read for each receipt before it is written, and one for the proofs, after.
    assert len(view.calls) == 3


def test_a_receipt_read_back_at_600_blocks_does_not_inherit_a_head_read_at_599(tmp_path, monkeypatch,
                                                                                  payer_journal):
    from reliquary.ledger import receipts as rc

    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    _, _, (_, older), _ = _two_announced(payer_journal, chain)
    # Two standing announcements no receipt lists, both young: each gets a receipt of its own.
    chain.head = older[1] + 100
    paths = po.rebuild_announcement_receipts(payer_journal, tmp_path / "r", published=set(), head=chain.head)
    by_key = {rc.receipt_key(json.loads(path.read_text()), path.name): path for path in paths}
    assert len(by_key) == 2
    # The publisher reads its receipts back in the order of their keys: the announcement of the last one.
    last = max(by_key)
    (announced,) = rc.announced_batches(json.loads(by_key[last].read_text()))
    block = announced["announced_block"]
    bucket = _published(monkeypatch)
    view = _view(chain)
    read_back = []

    def meanwhile(found):
        # The first receipt is read back 599 blocks after the last one's announcement, the last one at 600.
        if found != rc.INDEX_KEY:
            read_back.append(found)
            chain.head = block + po.PUBLICATION_GRACE_BLOCKS - 2 + len(read_back)

    bucket.after_get = meanwhile
    results = {r["key"]: r for r in asyncio.run(rc.publish(sorted(paths), execute=True, view=view))}
    assert read_back == sorted(by_key) and chain.head == block + 600
    # The head that proves is read once, after the last read-back: 600 blocks, not in time. A head read between
    # the two (599 blocks) would have made the last one's announcement executable.
    assert [r["action"] for r in results.values()] == ["written", "written"]
    assert (results[last]["proof"], results[last]["listed_block"]) == ("late", block + 600)
    assert {line["listed_block"] for lines in _proofs(bucket).values() for line in lines} == {block + 600}
    assert (announced["call_hash"], block) not in asyncio.run(rc.published_announcements())
    # One read for each receipt before it is written, and one for both proofs.
    assert len(view.calls) == 3


def test_a_proof_already_recorded_is_kept_and_nothing_is_read_for_it_again(tmp_path, monkeypatch, payer_journal):
    from reliquary.ledger import receipts as rc

    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    key, path, _ = _one_announced(payer_journal, chain, tmp_path)
    bucket = _published(monkeypatch)
    view = _view(chain)
    chain.head = key[1] + 5
    (result,) = asyncio.run(rc.publish([path], execute=True, view=view))
    assert (result["proof"], result["listed_block"]) == ("in_time", key[1] + 5)
    proved = {path.name: [{"call_hash": key[0], "announced_block": key[1], "listed_block": key[1] + 5}]}
    assert _proofs(bucket) == proved and len(view.calls) == 2
    # A day later the same receipt is published again: its line is there, with its proof.
    chain.head += DAY_BLOCKS
    (again,) = asyncio.run(rc.publish([path], execute=True, view=view))
    assert again == {"path": str(path), "key": result["key"], "bytes": result["bytes"], "action": "already_published"}
    assert _proofs(bucket) == proved and len(view.calls) == 2
    assert asyncio.run(rc.published_announcements()) == {key}


def _another_publisher(bucket, change):
    """Before this publisher's second write of the index (its proofs), another one changes it (``change``);
    returns the conditions of each write of the index that was tried."""
    from reliquary.ledger import receipts as rc

    tried = []

    def meanwhile(stored, conditions):
        if stored != rc.INDEX_KEY:
            return
        tried.append(conditions)
        if len(tried) == 2:
            index = json.loads(bucket.objects[rc.INDEX_KEY][0])
            change(index)
            bucket.objects[rc.INDEX_KEY] = (json.dumps(index).encode(), '"another publisher"')

    bucket.before_put = meanwhile
    return tried


def test_a_proof_another_publisher_recorded_meanwhile_is_kept_through_the_compare_and_swap(
        tmp_path, monkeypatch, payer_journal):
    from reliquary.ledger import receipts as rc

    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    key, path, _ = _one_announced(payer_journal, chain, tmp_path)
    bucket = _published(monkeypatch)
    # The receipt has been public since it was young; this publisher lists it again and reads the head late.
    bucket.objects[rc.receipt_key(json.loads(path.read_text()), path.name)] = (path.read_bytes(), '"0"')
    chain.head = key[1] + 700

    def in_time(index):
        index["receipts"][0]["announced_batches"][0]["listed_block"] = key[1] + 9

    tried = _another_publisher(bucket, in_time)
    view = _view(chain)
    (result,) = asyncio.run(rc.publish([path], execute=True, view=view))
    # Its write was refused; it read the index again and found nothing left to prove. The proof in time
    # stands, and the later reading is written nowhere.
    assert result["action"] == "already_published" and "proof" not in result and len(tried) == 2
    assert _proofs(bucket) == {path.name: [{"call_hash": key[0], "announced_block": key[1],
                                            "listed_block": key[1] + 9}]}
    assert asyncio.run(rc.published_announcements()) == {key} and len(view.calls) == 1


def test_a_line_another_publisher_adds_meanwhile_is_kept_and_the_proof_is_written_on_the_next_try(
        tmp_path, monkeypatch, payer_journal):
    from reliquary.ledger import receipts as rc

    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    key, path, _ = _one_announced(payer_journal, chain, tmp_path)
    bucket = _published(monkeypatch)
    chain.head = key[1] + 20
    theirs = {"key": f"{rc.PUBLIC_PREFIX}transfers/2026-11-27/another.json", "pass_day": "2026-11-27",
              "announced_batches": [{"call_hash": "0x" + "7c" * 32, "announced_block": 20_000, "listed_block": 20_004},
                                    {"call_hash": "0x" + "8d" * 32, "announced_block": 20_500, "listed_block": None}]}
    tried = _another_publisher(bucket, lambda index: index["receipts"].append(theirs))
    (result,) = asyncio.run(rc.publish([path], execute=True, view=_view(chain)))
    assert (result["action"], result["proof"], result["listed_block"]) == ("written", "in_time", key[1] + 20)
    # Three writes of the index were tried: the line, the proof (refused), the proof again.
    assert [sorted(c) for c in tried] == [["IfNoneMatch"], ["IfMatch"], ["IfMatch"]]
    assert tried[2]["IfMatch"] == '"another publisher"'
    # Their line is as they wrote it, their unproved announcement included: only this call's lines are proved.
    assert _proofs(bucket) == {
        path.name: [{"call_hash": key[0], "announced_block": key[1], "listed_block": key[1] + 20}],
        "another.json": theirs["announced_batches"]}


def test_a_head_is_reused_after_a_conflict_only_for_the_announcements_read_back_before_it(tmp_path, monkeypatch,
                                                                                          payer_journal):
    from reliquary.ledger import receipts as rc

    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    key, path, _ = _one_announced(payer_journal, chain, tmp_path)
    bucket = _published(monkeypatch)
    chain.head = key[1] + 20
    # Between this publisher's read of the head and its write of the proof, its own line gains an announcement
    # with no proof: one that was not read back before that head was read.
    added = {"call_hash": "0x" + "9e" * 32, "announced_block": key[1] + 1, "listed_block": None}
    tried = _another_publisher(bucket, lambda index: index["receipts"][0]["announced_batches"].append(added))
    view = _view(chain)
    (result,) = asyncio.run(rc.publish([path], execute=True, view=view))
    assert (result["action"], result["proof"], result["listed_block"]) == ("written", "in_time", key[1] + 20)
    # The proof was refused once and written on the next try, with the head already read: nothing is read again.
    assert len(tried) == 3 and len(view.calls) == 2
    # That head is the proof of the announcement read back before it, and of no other.
    assert _proofs(bucket) == {path.name: [{"call_hash": key[0], "announced_block": key[1],
                                            "listed_block": key[1] + 20}, added]}
    assert asyncio.run(rc.published_announcements()) == {key}


def test_a_line_that_is_not_read_back_from_the_index_gets_no_proof_and_the_chain_is_not_read_for_it(
        tmp_path, monkeypatch, payer_journal):
    from reliquary.ledger import receipts as rc

    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    key, path, _ = _one_announced(payer_journal, chain, tmp_path)
    bucket = _published(monkeypatch)
    view = _view(chain)
    chain.head = key[1] + 20

    def emptied(stored):
        # Right after this publisher wrote its line, the index is replaced by one that does not hold it.
        if stored == rc.INDEX_KEY:
            bucket.objects[rc.INDEX_KEY] = (json.dumps({"schema": rc.INDEX_SCHEMA, "receipts": []}).encode(),
                                            '"emptied"')

    bucket.after_put = emptied
    (result,) = asyncio.run(rc.publish([path], execute=True, view=view))
    assert (result["action"], result["proof"]) == ("written", "missing")
    assert result["detail"] == ("the receipt's line was not read back from the index: its announcements hold no "
                                "proof")
    assert _proofs(bucket) == {} and len(view.calls) == 1
    assert asyncio.run(rc.published_announcements()) == set()
    # A later call lists the receipt again and proves it at the head it then reads.
    bucket.after_put = None
    chain.head = key[1] + 30
    (again,) = asyncio.run(rc.publish([path], execute=True, view=view))
    assert (again["action"], again["proof"], again["listed_block"]) == ("already_published", "in_time", key[1] + 30)
    assert asyncio.run(rc.published_announcements()) == {key}


def test_a_receipt_with_no_announcement_is_told_nothing_of_a_proof_when_its_line_is_not_read_back(
        tmp_path, monkeypatch, journal):
    from reliquary.ledger import receipts as rc

    # The collector's own key pays at once: its receipt lists a paid batch and no announcement.
    paid = po.write_receipt(_pass(_ledger({PAID: {"5A": 0.01}}), journal, FakeChain(stake_rao=10**12, owners=OWNERS)),
                            tmp_path / "r")
    bucket = _published(monkeypatch)

    def emptied(stored):
        if stored == rc.INDEX_KEY:
            bucket.objects[rc.INDEX_KEY] = (json.dumps({"schema": rc.INDEX_SCHEMA, "receipts": []}).encode(),
                                            '"emptied"')

    bucket.after_put = emptied
    (result,) = asyncio.run(rc.publish([paid], execute=True))
    assert result == {"path": str(paid), "key": rc.receipt_key(json.loads(paid.read_text()), paid.name),
                      "bytes": len(paid.read_bytes()), "action": "written"}


def test_a_head_before_the_announcement_proves_nothing_and_says_so(tmp_path, monkeypatch, payer_journal):
    from reliquary.ledger import receipts as rc

    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    key, path, _ = _one_announced(payer_journal, chain, tmp_path)
    bucket = _published(monkeypatch)
    view = _view(chain)
    # A node whose finalized head is behind the announcement's block.
    chain.head = key[1] - 1
    (result,) = asyncio.run(rc.publish([path], execute=True, view=view))
    assert (result["action"], result["proof"]) == ("written", "missing") and "listed_block" not in result
    assert result["detail"] == (f"finalized block {key[1] - 1} is before announcement {key[0]} (block {key[1]}): "
                                "its announcements are listed with no proof")
    assert _proofs(bucket) == {path.name: [{"call_hash": key[0], "announced_block": key[1], "listed_block": None}]}
    assert asyncio.run(rc.published_announcements()) == set()
    # Once the node has caught up, a later call proves it at the head it reads then.
    chain.head = key[1] + 30
    (again,) = asyncio.run(rc.publish([path], execute=True, view=view))
    assert (again["action"], again["proof"], again["listed_block"]) == ("already_published", "in_time", key[1] + 30)
    assert asyncio.run(rc.published_announcements()) == {key}


def _went_back(low, high):
    return (f"finalized block {low} was read after finalized block {high} in the same call: the head read went "
            "back: its announcements are listed with no proof")


def _held_back(low, high):
    return (f"finalized block {low} was read after finalized block {high} in the same call: the head read went "
            "back: a receipt that shows an announced call's transfers is published within 600 blocks of its "
            "announcement, or once it has left the chain")


def test_a_head_read_at_600_blocks_then_at_599_proves_nothing_and_both_heights_are_said(tmp_path, monkeypatch,
                                                                                         payer_journal):
    from reliquary.ledger import receipts as rc

    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    paths, older, younger = _in_order(tmp_path, payer_journal, chain, ("younger", "older"))
    bucket = _published(monkeypatch)
    view = _view(chain)
    # The chain is read 600 blocks after the older announcement before the first receipt is written, and 599
    # blocks after it from then on: before the second would be written, and for the proof.
    chain.head = older[1] + 600

    def went_back(stored):
        if stored != rc.INDEX_KEY:
            chain.head = older[1] + 599

    bucket.after_put = went_back
    first, second = asyncio.run(rc.publish(paths, execute=True, view=view))
    # The older one's receipt is not written at a head below one already read: its transfers stay out of the
    # bucket and of the index.
    assert (second["action"], second["detail"]) == ("held", _held_back(older[1] + 599, older[1] + 600))
    assert second["key"] not in bucket.objects and list(_proofs(bucket)) == [paths[0].name]
    # The younger one's was written before the head went back; a head read below it proves nothing.
    assert (first["action"], first["proof"], first["detail"]) == ("written", "missing",
                                                                 _went_back(older[1] + 599, older[1] + 600))
    assert "listed_block" not in first and _proofs(bucket)[paths[0].name][0]["listed_block"] is None
    assert asyncio.run(rc.published_announcements()) == set() and len(view.calls) == 3
    # A later call reads the chain where it is. The younger one's proof is in time. The older announcement is
    # 600 blocks old with no receipt listing it: its receipt stays held, and a pass removes it.
    bucket.after_put = None
    chain.head = older[1] + 600
    first, second = asyncio.run(rc.publish(paths, execute=True, view=view))
    assert (first["action"], first["proof"], first["listed_block"]) == ("already_published", "in_time", older[1] + 600)
    assert second["action"] == "held" and f"still stands at finalized block {older[1] + 600}" in second["detail"]
    assert asyncio.run(rc.published_announcements()) == {younger}


@pytest.mark.parametrize("back", [10, 1, 0])
def test_a_receipt_is_not_written_at_a_head_below_the_highest_one_read_in_the_call(tmp_path, monkeypatch,
                                                                                   payer_journal, back):
    from reliquary.ledger import receipts as rc

    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    paths, older, younger = _in_order(tmp_path, payer_journal, chain, ("younger", "older"))
    bucket = _published(monkeypatch)
    view = _view(chain)
    chain.head = high = older[1] + 50
    stored_as = []

    def moved(stored):
        if stored != rc.INDEX_KEY:
            stored_as.append(stored)
            chain.head = high - back

    bucket.after_put = moved
    first, second = asyncio.run(rc.publish(paths, execute=True, view=view))
    if back:
        # Read below the head read for the first receipt: held, with both heights; neither its bytes nor a
        # line for it are written. The first one's proof is read below too, and is not written.
        assert (second["action"], second["detail"]) == ("held", _held_back(high - back, high))
        assert stored_as == [first["key"]] and second["key"] not in bucket.objects
        assert list(_proofs(bucket)) == [paths[0].name]
        assert (first["action"], first["proof"]) == ("written", "missing")
        assert asyncio.run(rc.published_announcements()) == set() and len(view.calls) == 3
        # A later call, the chain read where it is, publishes it and proves both.
        bucket.after_put = None
        chain.head = high + 5
        first, second = asyncio.run(rc.publish(paths, execute=True, view=view))
        assert (first["action"], first["proof"], first["listed_block"]) == ("already_published", "in_time", high + 5)
        assert (second["action"], second["proof"], second["listed_block"]) == ("written", "in_time", high + 5)
        assert second["key"] in bucket.objects
    else:
        # The same head as before: written, as ever.
        assert [(r["action"], r["proof"], r["listed_block"]) for r in (first, second)] == [
            ("written", "in_time", high)] * 2
        assert len(stored_as) == 2 and len(view.calls) == 3
    assert asyncio.run(rc.published_announcements()) == {older, younger}


def _in_order(tmp_path, journal, chain, order):
    """The receipts rebuilt for the two announcements of ``_two_announced`` while both are young, named so that
    a call publishes them in ``order`` ("older" then "younger", or the reverse): (their paths in that order,
    the older announcement's key, the younger one's)."""
    from reliquary.ledger import receipts as rc

    _, _, (_, older), (_, younger) = _two_announced(journal, chain)
    chain.head = older[1] + 5
    folder = tmp_path / "ordered"
    folder.mkdir()
    for path in po.rebuild_announcement_receipts(journal, tmp_path / "r", published=set(), head=chain.head):
        (announced,) = rc.announced_batches(json.loads(path.read_text()))
        age = "older" if announced["announced_block"] == older[1] else "younger"
        (folder / f"{order.index(age)}-{age}.json").write_bytes(path.read_bytes())
    paths = sorted(folder.glob("*.json"))
    assert [path.name for path in paths] == [f"{at}-{age}.json" for at, age in enumerate(order)]
    return paths, older, younger


def test_the_highest_head_read_in_the_call_is_the_one_a_proof_is_held_to_not_the_first(tmp_path, monkeypatch,
                                                                                       payer_journal):
    from reliquary.ledger import receipts as rc

    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    paths, older, younger = _in_order(tmp_path, payer_journal, chain, ("older", "younger"))
    bucket = _published(monkeypatch)
    view = _view(chain)
    # Three reads: 10 blocks after the older announcement before the first receipt is written, 600 blocks after
    # it before the second, and 599 for the proofs.
    chain.head = older[1] + 10
    heads = iter([older[1] + 600, older[1] + 599])

    def moved(stored):
        if stored != rc.INDEX_KEY:
            chain.head = next(heads)

    bucket.after_put = moved
    results = asyncio.run(rc.publish(paths, execute=True, view=view))
    # The head read for the proofs is above the first one read and below the highest: it proves nothing.
    assert [(r["action"], r["proof"]) for r in results] == [("written", "missing")] * 2
    assert [r["detail"] for r in results] == [_went_back(older[1] + 599, older[1] + 600)] * 2
    assert {line["listed_block"] for lines in _proofs(bucket).values() for line in lines} == {None}
    assert asyncio.run(rc.published_announcements()) == set() and len(view.calls) == 3


@pytest.mark.parametrize(("moved", "proof"), [(-1, "missing"), (0, "in_time"), (1, "in_time")])
def test_a_proof_is_written_at_a_head_not_below_the_highest_one_read_in_the_call(tmp_path, monkeypatch,
                                                                                  payer_journal, moved, proof):
    from reliquary.ledger import receipts as rc

    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    key, path, _ = _one_announced(payer_journal, chain, tmp_path)
    bucket = _published(monkeypatch)
    view = _view(chain)
    chain.head = key[1] + 20

    def meanwhile(stored):
        if stored != rc.INDEX_KEY:
            chain.head += moved

    bucket.after_put = meanwhile
    (result,) = asyncio.run(rc.publish([path], execute=True, view=view))
    assert (result["action"], result["proof"]) == ("written", proof) and len(view.calls) == 2
    if moved < 0:
        assert result["detail"] == _went_back(key[1] + 19, key[1] + 20) and "listed_block" not in result
        assert _proofs(bucket)[path.name][0]["listed_block"] is None
        assert asyncio.run(rc.published_announcements()) == set()
    else:
        # The same head, or a later one: it is the proof.
        assert result["listed_block"] == key[1] + 20 + moved
        assert _proofs(bucket)[path.name][0]["listed_block"] == key[1] + 20 + moved
        assert asyncio.run(rc.published_announcements()) == {key}


def test_a_proof_already_recorded_stays_when_the_head_read_goes_back(tmp_path, monkeypatch, payer_journal):
    from reliquary.ledger import receipts as rc

    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    _, _, (_, older), _ = _two_announced(payer_journal, chain)
    chain.head = older[1] + 100
    first, second = sorted(po.rebuild_announcement_receipts(payer_journal, tmp_path / "r", published=set(),
                                                            head=chain.head))
    bucket = _published(monkeypatch)
    view = _view(chain)
    (done,) = asyncio.run(rc.publish([first], execute=True, view=view))
    assert (done["proof"], done["listed_block"]) == ("in_time", older[1] + 100)
    kept = _proofs(bucket)[first.name]
    (listed,) = rc.announced_batches(json.loads(first.read_text()))
    # The second receipt is published by a call that lists the first again. The head read for the proof is
    # below the one read before the second was written.
    chain.head = older[1] + 200

    def went_back(stored):
        if stored != rc.INDEX_KEY:
            chain.head = older[1] + 150

    bucket.after_put = went_back
    results = asyncio.run(rc.publish([first, second], execute=True, view=view))
    assert [r["action"] for r in results] == ["already_published", "written"]
    assert "proof" not in results[0]
    assert (results[1]["proof"], results[1]["detail"]) == ("missing", _went_back(older[1] + 150, older[1] + 200))
    # The proof in time stands as it was written; the new line holds none.
    assert _proofs(bucket)[first.name] == kept and _proofs(bucket)[second.name][0]["listed_block"] is None
    assert asyncio.run(rc.published_announcements()) == {(listed["call_hash"], listed["announced_block"])}


def test_an_index_that_keeps_changing_leaves_the_line_with_no_proof_and_says_so(tmp_path, monkeypatch,
                                                                               payer_journal):
    from reliquary.ledger import receipts as rc

    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    key, path, _ = _one_announced(payer_journal, chain, tmp_path)
    bucket = _published(monkeypatch)
    chain.head = key[1] + 20
    tried = []

    def always(stored, conditions):
        if stored == rc.INDEX_KEY:
            tried.append(conditions)
            if len(tried) > 1:
                body, _ = bucket.objects[rc.INDEX_KEY]
                bucket.objects[rc.INDEX_KEY] = (body, f'"changed {len(tried)}"')

    bucket.before_put = always
    with pytest.raises(rc.ReceiptError, match="kept changing under the publisher"):
        asyncio.run(rc.publish([path], execute=True, view=_view(chain)))
    assert len(tried) == 1 + rc.INDEX_ATTEMPTS
    assert _proofs(bucket) == {path.name: [{"call_hash": key[0], "announced_block": key[1], "listed_block": None}]}
    assert asyncio.run(rc.published_announcements()) == set()


def test_a_receipt_that_is_not_read_back_from_the_bucket_gets_no_proof(tmp_path, monkeypatch, payer_journal):
    from reliquary.ledger import receipts as rc

    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    key, path, _ = _one_announced(payer_journal, chain, tmp_path)
    bucket = _published(monkeypatch)
    view = _view(chain)
    chain.head = key[1] + 20
    stored_as = rc.receipt_key(json.loads(path.read_text()), path.name)

    def lost(stored):
        if stored == stored_as:
            del bucket.objects[stored]

    bucket.after_put = lost
    (result,) = asyncio.run(rc.publish([path], execute=True, view=view))
    assert (result["action"], result["proof"]) == ("written", "missing")
    assert result["detail"] == ("the receipt was not read back from the bucket: its announcements are listed with "
                                "no proof")
    # The chain is not read for a proof it could not give.
    assert _proofs(bucket)[path.name][0]["listed_block"] is None and len(view.calls) == 1
    # Read back with other bytes, the same.
    bucket.after_put = lambda stored: bucket.objects.__setitem__(stored_as, (b"{}", '"x"')) if stored == stored_as \
        else None
    del bucket.objects[rc.INDEX_KEY]
    (other,) = asyncio.run(rc.publish([path], execute=True, view=view))
    assert (other["action"], other["proof"]) == ("written", "missing") and len(view.calls) == 2
    assert asyncio.run(rc.published_announcements()) == set()


X = "0x" + "5a" * 32


@pytest.mark.parametrize(("standing", "action"), [
    ([{"real": COLLECTOR, "call_hash": X, "height": 1_000}], "held"),
    ([{"real": COLLECTOR, "call_hash": X.upper().replace("X", "x"), "height": 1_000}], "held"),
    # Gone from the chain: nobody can execute it any more.
    ([], "written"),
    # Another account's announcement, another call: not what these transfers execute.
    ([{"real": "5Another", "call_hash": X, "height": 1_000}], "written"),
    ([{"real": COLLECTOR, "call_hash": "0x" + "6b" * 32, "height": 1_000}], "written"),
    # The same call announced again, in a block the receipt does not name: these transfers execute it too.
    ([{"real": COLLECTOR, "call_hash": X, "height": 1_001}], "held"),
    ([{"real": COLLECTOR, "call_hash": X, "height": 400}], "held"),
    ([{"real": COLLECTOR, "call_hash": X, "height": None}], "held"),
    # ... unless that one is still young: its own receipt can list it in time.
    ([{"real": COLLECTOR, "call_hash": X, "height": 1_002}], "written"),
    ([{"real": "5Another", "call_hash": X, "height": 1_000}, {"real": COLLECTOR, "call_hash": X, "height": 1_002},
      {"real": COLLECTOR, "call_hash": X, "height": 1_000}], "held"),
])
def test_what_stands_on_the_chain_decides_whether_a_receipt_is_published(tmp_path, monkeypatch, standing, action):
    from reliquary.ledger import receipts as rc

    receipt = {"schema": po.PAYOUT_RECEIPT_SCHEMA, "mode": po.MODE_EXECUTE, "pass_day": "2026-11-28", "as_of": 1.0,
               "collector_coldkey": COLLECTOR, "payer": PAYER, "paid": {"rao": 0, "transfers": 0}, "stopped": None,
               "batches": [{"batch_id": "b1", "state": po.BATCH_ANNOUNCED, "transfers": [],
                            "announcement": {"call_hash": X, "announced_block": 1_000}}]}
    path = tmp_path / "payout-2026-11-28-execute.json"
    path.write_text(json.dumps(receipt))
    bucket = _published(monkeypatch)
    head = 1_000 + po.PUBLICATION_GRACE_BLOCKS + 1
    (result,) = asyncio.run(rc.publish([path], execute=True, view=_fixed_view(head, standing)))
    assert result["action"] == action
    if action == "held":
        assert bucket.objects == {} and f"at finalized block {head}" in result["detail"]
    else:
        (entry,) = json.loads(bucket.objects[rc.INDEX_KEY][0])["receipts"]
        # Listed once nobody could read it in time: the index does not show it listed in time.
        assert entry["announced_batches"] == [{"call_hash": X, "announced_block": 1_000, "listed_block": head}]
        assert asyncio.run(rc.published_announcements()) == set()
        assert rc.index_announcements(json.loads(bucket.objects[rc.INDEX_KEY][0])) == {(X, 1_000)}


def test_a_receipt_is_held_for_a_standing_announcement_it_shows_without_naming_it(tmp_path, monkeypatch,
                                                                                   payer_journal):
    from reliquary.ledger import receipts as rc

    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    config = _config(payer=PAYER, payer_delay=DAY_BLOCKS, batch_size=1)
    everything = _ledger({PAID: {"5A": 0.01, "5B": 0.02}})
    # A first pass announces a batch, and its receipt is never published.
    _delay_pass([o for o in everything if o.hotkey == "5A"], payer_journal, chain, config=config)
    (unlisted,) = chain.announcements
    chain.head += 100
    # A second pass, while that one is young, announces another batch. Its receipt names its own announcement
    # only, and shows the transfers of the one it found standing.
    receipt = _delay_pass(everything, payer_journal, chain, config=config, published_announcements=set())
    (_, named) = chain.announcements
    assert [(a["call_hash"], a["announced_block"]) for a in rc.announced_batches(receipt)] == [
        (named["call_hash"], named["height"])]
    assert rc.shown_calls(receipt) == {unlisted["call_hash"], named["call_hash"]}
    path = po.write_receipt(receipt, tmp_path / "r")
    bucket = _published(monkeypatch)
    # Published once the first has stood 600 blocks, it would give anyone that call: held, for it alone.
    chain.head = unlisted["height"] + po.PUBLICATION_GRACE_BLOCKS
    (held,) = asyncio.run(rc.publish([path], execute=True, view=_view(chain)))
    assert held["action"] == "held" and bucket.objects == {}
    assert f"announcement {unlisted['call_hash']} (block {unlisted['height']})" in held["detail"]
    assert named["call_hash"] not in held["detail"]
    # Once the index lists that one (its own receipt was published in time after all), nothing holds this one.
    listed = {"schema": rc.INDEX_SCHEMA, "receipts": [{"key": f"{rc.PUBLIC_PREFIX}transfers/2026-11-28/k.json",
                                                       "pass_day": "2026-11-28", "announced_batches": [
        {"call_hash": unlisted["call_hash"], "announced_block": unlisted["height"],
         "listed_block": unlisted["height"] + 5}]}]}
    bucket.objects[rc.INDEX_KEY] = (json.dumps(listed).encode(), '"0"')
    (written,) = asyncio.run(rc.publish([path], execute=True, view=_view(chain)))
    assert written["action"] == "written"
    # Its own announcement is still young: this line lists it in time.
    assert asyncio.run(rc.published_announcements()) == {(unlisted["call_hash"], unlisted["height"]),
                                                         (named["call_hash"], named["height"])}


def test_an_announcement_found_a_day_after_it_landed_unseen_is_removed_and_announced_again(payer_journal):
    from reliquary.ledger import receipts as rc

    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    chain.on_submit = "raise_before"
    _delay_pass(obligations, payer_journal, chain, wait_seconds=0)
    assert payer_journal.batches()[0]["state"] == po.BATCH_ANNOUNCING
    chain._run(chain.submitted[0])      # it reached the chain after all
    chain.on_submit = "include"
    chain.head += DAY_BLOCKS            # and no pass ran for a day
    # The journal held nothing as announced before this pass: no receipt could list it while it was young.
    receipt = _delay_pass(obligations, payer_journal, chain, published_announcements=set())
    (batch,) = payer_journal.batches()
    assert [b["state"] for b in receipt["recovered"]] == [po.BATCH_ANNOUNCED]
    assert _sent(chain) == [("announce", 0), ("withdraw", 1)] and batch["state"] == po.BATCH_WITHDRAWN
    assert chain.announcements == [] and chain.stake == 10**12 and receipt["stopped"] is None
    assert rc.announced_batches(receipt) == [{"call_hash": batch["call_hash"],
                                              "announced_block": batch["announced_block"]}]
    again = _delay_pass(obligations, payer_journal, chain)
    assert [b["state"] for b in again["batches"]] == [po.BATCH_ANNOUNCED] and _sent(chain)[-1] == ("announce", 2)


def test_an_announcement_settled_within_600_blocks_is_listed_by_that_pass_receipt_and_executed_after(
        tmp_path, monkeypatch, payer_journal):
    from reliquary.ledger import receipts as rc

    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    chain.on_submit = "raise_before"
    _delay_pass(obligations, payer_journal, chain, wait_seconds=0)
    chain._run(chain.submitted[0])      # it reached the chain after all
    chain.on_submit = "include"
    chain.head += po.PUBLICATION_GRACE_BLOCKS - 10
    receipt = _delay_pass(obligations, payer_journal, chain, published_announcements=set())
    (batch,) = payer_journal.batches()
    key = po.announcement_key(batch)
    # Found while it is young: it waits, and this pass's receipt names it.
    assert [b["state"] for b in receipt["recovered"]] == [po.BATCH_ANNOUNCED] and receipt["stopped"] is None
    assert _sent(chain) == [("announce", 0)] and batch["state"] == po.BATCH_ANNOUNCED and not batch["withdraw"]
    assert rc.announced_batches(receipt) == [{"call_hash": key[0], "announced_block": key[1]}]
    _published(monkeypatch)
    path = po.write_receipt(receipt, tmp_path / "r")
    assert [r["action"] for r in asyncio.run(rc.publish([path], execute=True, view=_view(chain)))] == ["written"]
    listed = asyncio.run(rc.published_announcements())
    assert listed == {key}
    chain.head = key[1] + DAY_BLOCKS
    paid = _delay_pass(obligations, payer_journal, chain, published_announcements=listed)
    assert [b["state"] for b in paid["batches"]] == [po.BATCH_FINALIZED] and _sent(chain)[-1] == ("execute", 1)


def test_a_pass_resumed_on_a_batch_already_past_its_delay_publishes_none_of_its_transfers_and_does_not_execute_it(
        tmp_path, monkeypatch, payer_journal):
    from reliquary.ledger import cli
    from reliquary.ledger import receipts as rc

    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    # Announced; the pass wrote no receipt, and nothing ran until the batch was past its delay: whoever is
    # given its transfers now can execute it.
    obligations = _announced(payer_journal, chain, {"5A": 0.01, "5B": 0.02})
    (batch,) = payer_journal.batches()
    stores, opened = _buckets(monkeypatch)
    config = _config(payer=PAYER, payer_delay=DAY_BLOCKS)
    folder = tmp_path / "receipts"
    keys = {"access_key_id": "publish-id", "secret_access_key": "publish-secret"}
    found = asyncio.run(cli.standing_announcements(payer_journal, folder, config=config, execute=True, chain=chain,
                                                   bucket="payouts-public", publish_with=keys))
    # No receipt is rebuilt for it, and nothing is written to the bucket.
    assert found == {"listed": set(), "rebuilt": [], "published": 0} and not folder.exists()
    assert opened == [keys] and all(store.objects == {} for store in stores.values())

    def publish(path):
        return [r["action"] for r in asyncio.run(rc.publish([path], execute=True, bucket="payouts-public",
                                                            view=cli._standing_from(chain, config), **keys))]

    def public():
        return b"".join(body for store in stores.values() for body, _ in store.objects.values()).decode()

    # The pool refuses the removal: the announcement still stands. The pass executed nothing, and the receipt
    # it wrote, which shows the batch's transfers, is not published.
    chain.on_submit = "reject"
    refused = _delay_pass(obligations, payer_journal, chain, published_announcements=found["listed"])
    assert _sent(chain) == [("announce", 0), ("withdraw", 1)] and len(chain.announcements) == 1
    assert refused["announced"][0]["transfers"] == batch["transfers"] and chain.stake == 10**12
    kept = po.write_receipt(refused, folder)
    assert publish(kept) == ["held"] and public() == ""
    assert set(_states(payer_journal, obligations).values()) == {ob.RESERVED}
    # The next pass removes it: still no execution. Its obligations are due again, and only now are the
    # receipts that show its transfers published: no announcement of that call is left to execute.
    chain.on_submit = "include"
    removed = _delay_pass(obligations, payer_journal, chain, published_announcements=found["listed"])
    assert [kind for kind, _ in _sent(chain)] == ["announce", "withdraw", "withdraw"]
    assert chain.announcements == [] and chain.stake == 10**12
    assert [b["state"] for b in removed["batches"]] == [po.BATCH_WITHDRAWN]
    assert set(_states(payer_journal, obligations).values()) == {ob.DUE}
    assert publish(kept) == ["written"] and publish(po.write_receipt(removed, folder)) == ["written"]
    for transfer in batch["transfers"]:
        assert transfer["coldkey"] in public()
    # The index never shows that announcement listed in time: no pass would have executed it.
    assert asyncio.run(rc.published_announcements(bucket="payouts-public", **keys)) == set()
    again = _delay_pass(obligations, payer_journal, chain)
    assert [b["state"] for b in again["batches"]] == [po.BATCH_ANNOUNCED]


def test_after_an_interruption_between_an_announcement_and_its_receipt_a_pass_publishes_one_before_it_executes(
        tmp_path, monkeypatch, payer_journal):
    from reliquary.ledger import cli
    from reliquary.ledger import receipts as rc

    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations = _announced(payer_journal, chain)      # announced; the pass wrote no receipt
    (batch,) = payer_journal.batches()
    key = po.announcement_key(batch)
    chain.head = young = key[1] + po.PUBLICATION_GRACE_BLOCKS - 1       # the next pass runs while it is young
    name = f"payout-{PASS_DAY.isoformat()}-announcement-{batch['batch_id']}.json"
    stores, opened = _buckets(monkeypatch)
    config = _config(payer=PAYER, payer_delay=DAY_BLOCKS)
    folder = tmp_path / "receipts"
    keys = {"access_key_id": "publish-id", "secret_access_key": "publish-secret"}

    def standing(**kwargs):
        return asyncio.run(cli.standing_announcements(payer_journal, folder, config=config, chain=chain, **kwargs))

    # A dry run reads the index, and writes nothing.
    assert standing(execute=False, bucket="payouts-public") == {"listed": set(), "rebuilt": [], "published": 0}
    assert not folder.exists() and opened == [{}]
    # An execution without the publishing credentials rebuilds the receipt, and leaves it to ``publish``:
    # the pass does not execute the batch, and does not remove its announcement yet.
    found = standing(execute=True, bucket="payouts-public")
    assert found == {"listed": set(), "rebuilt": [name], "published": 0}
    assert [p.name for p in folder.glob("*.json")] == [name] and stores["payouts-public"].objects == {}
    held = _delay_pass(obligations, payer_journal, chain, published_announcements=found["listed"])
    assert held["stopped"] is None and held["unpublished_announcements"] == [batch["batch_id"]]
    assert _sent(chain) == [("announce", 0)]
    # With them, it publishes the receipt where it is told, with those credentials, the chain read first,
    # and reads that bucket's index again: the announcement is listed in time.
    opened.clear()
    found = standing(execute=True, bucket="payouts-public", publish_with=keys)
    assert found == {"listed": {key}, "rebuilt": [name], "published": 1}
    assert opened == [keys, keys, keys] and set(stores) == {"payouts-public"}
    (entry,) = json.loads(stores["payouts-public"].objects[rc.INDEX_KEY][0])["receipts"]
    assert entry["key"] == f"{rc.PUBLIC_PREFIX}transfers/{PASS_DAY.isoformat()}/{name}"
    assert entry["announced_batches"] == [{"call_hash": key[0], "announced_block": key[1], "listed_block": young}]
    published = json.loads(stores["payouts-public"].objects[entry["key"]][0])
    assert published["unreported"][0]["transfers"] == batch["transfers"]
    # Listed, nothing more is rebuilt or published; past its delay, the pass executes the batch.
    opened.clear()
    chain.head = key[1] + DAY_BLOCKS
    assert standing(execute=True, bucket="payouts-public", publish_with=keys) == {
        "listed": {key}, "rebuilt": [], "published": 0}
    assert opened == [keys]
    paid = _delay_pass(obligations, payer_journal, chain, published_announcements=found["listed"])
    assert paid["stopped"] is None and [b["state"] for b in paid["batches"]] == [po.BATCH_FINALIZED]
    # With no announcement standing, the bucket is not read.
    opened.clear()
    assert standing(execute=True, bucket="payouts-public", publish_with=keys) == {
        "listed": set(), "rebuilt": [], "published": 0}
    assert opened == []


def test_the_publisher_of_a_pass_reads_the_chain_for_that_pass_payer_and_collector_only():
    from reliquary.ledger import cli

    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    chain.announcements.append({"real": COLLECTOR, "call_hash": X, "height": 7})
    view = cli._standing_from(chain, _config(payer=PAYER, payer_delay=DAY_BLOCKS))
    head, standing = asyncio.run(view({"payer": PAYER, "collector_coldkey": COLLECTOR}))
    assert head == chain.head and standing == [{"real": COLLECTOR, "call_hash": X, "height": 7}]
    for other in ({"payer": "5AnotherPayer", "collector_coldkey": COLLECTOR},
                  {"payer": PAYER, "collector_coldkey": "5AnotherCollector"}, {"collector_coldkey": COLLECTOR}):
        with pytest.raises(ValueError, match="another payer's or another collector's"):
            asyncio.run(view(other))


def _two_announced(journal, chain):
    """Three obligations; the first two announced a day ago in a batch each: (all three, the pass's config,
    the first batch's id and key, the second's)."""
    config = _config(payer=PAYER, payer_delay=DAY_BLOCKS, batch_size=1)
    everything = _ledger({PAID: {"5A": 0.01, "5B": 0.02, "5C": 0.03}})
    announced = _delay_pass([o for o in everything if o.hotkey != "5C"], journal, chain, config=config)
    first, second = [b["batch_id"] for b in announced["batches"]]
    keys = {b["batch_id"]: po.announcement_key(b) for b in journal.batches()}
    chain.head += DAY_BLOCKS
    return everything, config, (first, keys[first]), (second, keys[second])


def test_while_a_paid_batch_is_unpublished_a_pass_sends_removals_and_nothing_else(payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    everything, config, (listed, listed_key), (late, _) = _two_announced(payer_journal, chain)
    receipt = _delay_pass(everything, payer_journal, chain, config=config, unpublished=["0xabc"],
                          published_announcements={listed_key})
    assert receipt["stopped"].startswith("1 paid batch(es) of earlier passes are in local receipts")
    # The announcement no receipt listed in time is removed all the same: a removal pays nothing. The batch
    # that is listed, past its delay and due is not executed, and what became due is not announced.
    assert _sent(chain) == [("announce", 0), ("announce", 1), ("withdraw", 2)]
    assert [(b["batch_id"], b["state"]) for b in receipt["batches"]] == [(late, po.BATCH_WITHDRAWN)]
    assert {b["batch_id"]: b["state"] for b in payer_journal.batches()} == {
        listed: po.BATCH_ANNOUNCED, late: po.BATCH_WITHDRAWN}
    assert [(a["call_hash"], a["height"]) for a in chain.announcements] == [listed_key] and chain.stake == 10**12
    assert [item["status"] for item in receipt["announced"]] == [po.ANNOUNCEMENT_READY, po.ANNOUNCEMENT_WITHDRAW]
    assert receipt["planned"]["transfers"] == 1 and receipt["paid"]["rao"] == 0
    # With nothing left to remove, such a pass sends nothing at all.
    quiet = _delay_pass(everything, payer_journal, chain, config=config, unpublished=["0xabc"],
                        published_announcements={listed_key})
    assert quiet["stopped"] == receipt["stopped"] and quiet["batches"] == [] and len(_sent(chain)) == 3
    # Once that receipt is published, the next pass executes the listed batch and announces what is due.
    done = _delay_pass(everything, payer_journal, chain, config=config, published_announcements={listed_key})
    assert done["stopped"] is None and [kind for kind, _ in _sent(chain)[3:]] == ["execute", "announce", "announce"]


@pytest.mark.parametrize("stop", ["stray announcement", "a second proxy of the payer"])
def test_a_pass_stopped_for_anything_but_its_journal_still_removes_a_late_announcement(payer_journal, stop):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    everything, config, (listed, listed_key), (late, _) = _two_announced(payer_journal, chain)
    if stop == "stray announcement":
        chain.announcements.append({"real": COLLECTOR, "call_hash": "0x" + "cd" * 32, "height": chain.head})
        said = "that this journal does not hold as open"
    else:
        chain.proxies.append({"delegate": PAYER, "proxy_type": "Any", "delay": 0})
        said = "must hold one proxy on the collector's coldkey"
    receipt = _delay_pass(everything, payer_journal, chain, config=config, published_announcements={listed_key})
    assert said in receipt["stopped"]
    # The removal is sent, and it alone: the listed batch, past its delay, is not executed; nothing is announced.
    assert _sent(chain) == [("announce", 0), ("announce", 1), ("withdraw", 2)]
    assert [(b["batch_id"], b["state"]) for b in receipt["batches"]] == [(late, po.BATCH_WITHDRAWN)]
    assert payer_journal.batch(listed)["state"] == po.BATCH_ANNOUNCED and chain.stake == 10**12
    assert [(a["call_hash"], a["height"]) for a in chain.announcements if a["call_hash"] != "0x" + "cd" * 32] == [
        listed_key]


@pytest.mark.parametrize("stop", ["nonce", "needs a person"])
def test_a_pass_that_does_not_know_its_journal_sends_nothing_not_even_a_removal(payer_journal, stop):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    everything, config, (listed, listed_key), (late, _) = _two_announced(payer_journal, chain)
    if stop == "nonce":
        chain.nonce += 1            # another extrinsic was signed with the payer's key
    else:
        # The listed batch's announcement left the chain in a way this journal cannot read: an earlier pass,
        # which saw every announcement listed, left it to a person.
        chain.announcements = [a for a in chain.announcements if (a["call_hash"], a["height"]) != listed_key]
        gone = _delay_pass(everything, payer_journal, chain, config=config)
        assert gone["stopped"] is not None and payer_journal.needs_person()
    sent = _sent(chain)
    receipt = _delay_pass(everything, payer_journal, chain, config=config, published_announcements={listed_key})
    assert receipt["stopped"] is not None and receipt["batches"] == [] and _sent(chain) == sent
    # The receipt says the late announcement is to be removed. It still stands, and the journal was not
    # written: the pass that knows its journal again marks it and removes it.
    (item,) = [item for item in receipt["announced"] if item["batch_id"] == late]
    assert item["status"] == po.ANNOUNCEMENT_WITHDRAW and not payer_journal.batch(late)["withdraw"]
    assert any((a["call_hash"], a["height"]) != listed_key for a in chain.announcements) and chain.stake == 10**12


def test_a_removal_that_fails_under_a_stop_is_said_after_what_stopped_the_pass(payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    everything, config, (listed, listed_key), (late, _) = _two_announced(payer_journal, chain)
    chain.on_submit = "reject"
    receipt = _delay_pass(everything, payer_journal, chain, config=config, unpublished=["0xabc"],
                          published_announcements={listed_key})
    first, _, then = receipt["stopped"].partition(". Then: ")
    assert first.startswith("1 paid batch(es) of earlier passes") and f"batch {late}" in then
    assert _sent(chain) == [("announce", 0), ("announce", 1), ("withdraw", 2)] and len(chain.announcements) == 2


def test_a_receipt_with_a_paid_batch_and_a_late_announcement_is_published_once_the_pass_removed_it(
        tmp_path, monkeypatch, payer_journal):
    from reliquary.ledger import cli
    from reliquary.ledger import receipts as rc

    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    config = _config(payer=PAYER, payer_delay=DAY_BLOCKS, batch_size=1)
    everything = _ledger({PAID: {"5A": 0.01, "5B": 0.02, "5C": 0.03}})
    folder = tmp_path / "receipts"
    bucket = _published(monkeypatch)
    view = cli._standing_from(chain, config)

    def publish():
        results = asyncio.run(rc.publish(sorted(folder.glob("*.json")), execute=True, view=view))
        return sorted(r["action"] for r in results)

    def unpublished():
        return asyncio.run(cli.unpublished_paid_batches(folder, strict=True))

    def public():
        return b"".join(body for body, _ in bucket.objects.values()).decode()

    # Day 1: a batch is announced, and its receipt published at once.
    first = _delay_pass([o for o in everything if o.hotkey == "5A"], payer_journal, chain, config=config, now=NOW)
    po.write_receipt(first, folder)
    assert publish() == ["written"]
    (paid_key,) = [(a["call_hash"], a["height"]) for a in chain.announcements]
    # Day 2: that batch is paid and a second one announced, in one receipt; its publication fails all day.
    chain.head += DAY_BLOCKS
    second = _delay_pass([o for o in everything if o.hotkey != "5C"], payer_journal, chain, config=config,
                         now=NOW + 1, published_announcements=asyncio.run(rc.published_announcements()))
    assert [b["state"] for b in second["batches"]] == [po.BATCH_FINALIZED, po.BATCH_ANNOUNCED]
    po.write_receipt(second, folder)
    (late,) = chain.announcements
    late_transfers = second["batches"][1]["transfers"]
    paid = chain.stake
    # Day 3: the second announcement is past its delay, and the receipt that shows its transfers is held. It
    # lists a paid batch too: the pass stops on it.
    chain.head += DAY_BLOCKS
    assert publish() == ["already_published", "held"] and late_transfers[0]["coldkey"] not in public()
    assert unpublished() == [second["batches"][0]["extrinsic_hash"].lower()]
    third = _delay_pass(everything, payer_journal, chain, config=config, now=NOW + 2, unpublished=unpublished(),
                        published_announcements=asyncio.run(rc.published_announcements()))
    # The stopped pass removed the late announcement, and did nothing else: it executed nothing, announced
    # nothing, and the transfers held were still not public when it ended.
    assert third["stopped"].startswith("1 paid batch(es) of earlier passes")
    assert [(b["state"], b["transfers"]) for b in third["batches"]] == [(po.BATCH_WITHDRAWN, late_transfers)]
    assert [kind for kind, _ in _sent(chain)] == ["announce", "execute", "announce", "withdraw"]
    assert chain.announcements == [] and chain.stake == paid and late_transfers[0]["coldkey"] not in public()
    po.write_receipt(third, folder)
    # Nothing of that call stands any more: both receipts are published, the paid batch is in the index, and
    # the removed announcement is not shown listed in time.
    assert publish() == ["already_published", "written", "written"] and unpublished() == []
    assert late_transfers[0]["coldkey"] in public()
    assert asyncio.run(rc.published_announcements()) == {paid_key}
    assert (late["call_hash"], late["height"]) in rc.index_announcements(json.loads(bucket.objects[rc.INDEX_KEY][0]))
    # Day 4: nothing is held back; what was withdrawn and what became due are announced.
    fourth = _delay_pass(everything, payer_journal, chain, config=config, now=NOW + 3, unpublished=unpublished(),
                         published_announcements=asyncio.run(rc.published_announcements()))
    assert fourth["stopped"] is None and [b["state"] for b in fourth["batches"]] == [po.BATCH_ANNOUNCED] * 2


def test_the_index_that_cannot_be_read_stops_an_execution_and_leaves_a_dry_run_unchecked(tmp_path, monkeypatch,
                                                                                         payer_journal):
    from unittest.mock import AsyncMock

    from reliquary.ledger import cli
    from reliquary.ledger import receipts as rc

    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations = _announced(payer_journal, chain)
    config = _config(payer=PAYER, payer_delay=DAY_BLOCKS)
    monkeypatch.setattr(rc, "published_announcements", AsyncMock(side_effect=RuntimeError("no bucket")))
    with pytest.raises(RuntimeError, match="no bucket"):
        asyncio.run(cli.standing_announcements(payer_journal, tmp_path / "r", config=config, execute=True))
    found = asyncio.run(cli.standing_announcements(payer_journal, tmp_path / "r", config=config, execute=False))
    assert found == {"listed": None, "rebuilt": [], "published": 0} and not (tmp_path / "r").exists()
    # A journal kept for another payer says nothing here: the pass stops on it, and nothing is rebuilt.
    other = _config(payer="5AnotherPayer", payer_delay=DAY_BLOCKS)
    assert asyncio.run(cli.standing_announcements(payer_journal, tmp_path / "r", config=other, execute=True)) == {
        "listed": set(), "rebuilt": [], "published": 0}
    assert obligations and not (tmp_path / "r").exists()


def test_paid_batches_are_looked_for_in_the_index_of_the_bucket_named(tmp_path, monkeypatch, journal):
    from reliquary.ledger import cli
    from reliquary.ledger import receipts as rc

    obligations = _ledger({PAID: {"5A": 0.01}})
    receipt = _pass(obligations, journal, FakeChain(stake_rao=10**12, owners=OWNERS))
    path = po.write_receipt(receipt, tmp_path / "receipts")
    paid = sorted(b["extrinsic_hash"].lower() for b in receipt["batches"])
    stores, opened = _buckets(monkeypatch)
    keys = {"access_key_id": "publish-id", "secret_access_key": "publish-secret"}
    asyncio.run(rc.publish([path], execute=True, bucket="payouts-public", **keys))
    # Published in a bucket of its own: the default bucket's index does not list the batch.
    opened.clear()
    assert asyncio.run(cli.unpublished_paid_batches(tmp_path / "receipts", strict=True)) == paid
    assert opened == [{}]
    assert asyncio.run(cli.unpublished_paid_batches(tmp_path / "receipts", strict=True, bucket="payouts-public",
                                                    **keys)) == []
    assert opened == [{}, keys] and rc.INDEX_KEY in stores["payouts-public"].objects


# -- a pass announces only while the announcement watch is watching ------------------------------------------------


def _unread(config):
    return {**_watching(config), "observation": None, "error": "HTTP 403 rate limit exceeded"}


_UNWATCHED = {
    "not read": (lambda config: None, "the announcement watch's last observation was not read"),
    "unreadable": (_unread, "could not be read on GitHub: HTTP 403 rate limit exceeded"),
    "no observation": (lambda config: {**_watching(config), "observation": None},
                       "no run of the announcement watch created on main in the last 3 hours observed the "
                       "chain completely and wrote its report"),
    "three hours old": (lambda config: _watching(config, age=3 * 3600.0), "3.00 hours ago, not less than 3 hours"),
    "another payer": (lambda config: _watching(config, payer="5AnotherPayer"),
                      "payer 5AnotherPayer, not this pass's collector 5Collector and payer 5Payer"),
    "no payer": (lambda config: _watching(config, payer=None),
                 "payer none, not this pass's collector 5Collector and payer 5Payer"),
    "another collector": (lambda config: _watching(config, collector="5AnotherCollector"),
                          "collector 5AnotherCollector and payer 5Payer, not this pass's"),
    "dated after the clock": (lambda config: _watching(config, age=-301.0),
                              "301 s after GitHub's own clock"),
    "blocked by the watch": (lambda config: _watching(config, new_announcements="blocked",
                                                      blocked_by=["open cap", "unknown announcement"]),
                             "and blocks new announcements: open cap, unknown announcement"),
    "nothing said of new announcements": (lambda config: _watching(config, new_announcements=None, verdict_steps=[]),
                                          "said nothing of new announcements: its run has no step named"),
    "a verdict that does not read": (lambda config: _watching(config, new_announcements=None,
                                                              verdict_steps=[["New announcements", "skipped"]]),
                                     "does not read: step 'New announcements' (skipped)"),
    "no clock of GitHub's": (lambda config: {**_watching(config), "github_at": None},
                             "were read with no Date from GitHub: the age of its observation is not known"),
    "a clock far from GitHub's": (lambda config: {**_watching(config), "clock_skew_seconds": -301.0},
                                  "was 301 s behind this host's when it answered, more than 300 s: one of the two "
                                  "clocks is wrong"),
    "clocks that were not compared": (lambda config: {**_watching(config), "clock_skew_seconds": None},
                                      "was not compared with this host's"),
    "three hours old for GitHub": (lambda config: {**_watching(config, age=3 * 3600.0 - 100), "github_at": NOW + 200,
                                                   "clock_skew_seconds": 200.0},
                                   "3.03 hours ago, not less than 3 hours"),
    "a run created three hours ago": (
        lambda config: _watching(config, run_created_at=watch_proof._utc(NOW - 3 * 3600.0)),
        f"(block 20900, run 77) in a run created at {watch_proof._utc(NOW - 3 * 3600.0)}: 3.00 hours ago, not less "
        "than 3 hours"),
    "a run with no creation time": (lambda config: _watching(config, run_created_at=None),
                                    "in a run whose creation time does not read (None)"),
    "a reading that does not say when it was made": (
        lambda config: {k: v for k, v in _watching(config).items() if k != "monotonic_at"},
        "is not known on this host's monotonic clock (None): the age of its observation is not known"),
    "a reading that does not say what the wall clock read": (
        lambda config: {k: v for k, v in _watching(config).items() if k != "read_at"},
        "is not known on this host's wall clock (None; 0.0 s on its monotonic clock)"),
    "two seconds short of three hours old": (
        lambda config: _watching(config, age=3 * 3600.0 - 2.0),
        "(block 20900, run 77): 3.00 hours ago, not less than 3 hours less a margin of 2 s"),
    "a run created two seconds short of three hours ago": (
        lambda config: _watching(config, run_created_at=watch_proof._utc(NOW - 3 * 3600.0 + 2.0)),
        f"in a run created at {watch_proof._utc(NOW - 3 * 3600.0 + 2.0)}: 3.00 hours ago, not less than 3 hours "
        "less a margin of 2 s"),
}


def test_a_pass_under_a_watch_that_watches_announces_and_its_receipt_keeps_what_was_read(payer_journal):
    config = _config(payer=PAYER, payer_delay=DAY_BLOCKS)
    obligations = _ledger({PAID: {"5A": 0.01, "5B": 0.02}})
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    watch = _watching(config, age=3 * 3600.0 - 3)             # a second inside three hours less the margin
    receipt = _delay_pass(obligations, payer_journal, chain, config=config, watch=watch)
    assert receipt["stopped"] is None and _sent(chain) == [("announce", 0)]
    assert receipt["watch"] == {"read_at": NOW, "github_at": NOW, "clock_skew_seconds": 0.0,
                                "source": list(watch_proof.RUNS_URLS),
                                "observation": watch["observation"], "error": None, "max_age_seconds": 3 * 3600,
                                "margin_seconds": 2.0, "elapsed_seconds": 0.0, "wall_elapsed_seconds": 0.0,
                                "judged_at": NOW, "refusal": None}
    from reliquary.ledger.cli import render_payout

    seen = watch["observation"]
    assert (f"  announcement watch: observed at {seen['at_utc']}, block 20900, collector 5Collector, payer 5Payer "
            "(run 77), new announcements allowed") in render_payout(receipt).splitlines()
    receipt["watch"]["observation"] = {**seen, "new_announcements": "blocked", "blocked_by": ["open cap", "receipts"]}
    assert "(run 77), new announcements blocked (open cap, receipts)" in render_payout(receipt)
    receipt["watch"]["observation"] = {**seen, "new_announcements": None}
    assert "(run 77), new announcements not said" in render_payout(receipt)


@pytest.mark.parametrize("case", sorted(_UNWATCHED))
def test_a_pass_announces_nothing_unless_the_watch_observed_recently_for_its_collector_and_payer(payer_journal, case):
    reading, why = _UNWATCHED[case]
    config = _config(payer=PAYER, payer_delay=DAY_BLOCKS)
    obligations = _ledger({PAID: {"5A": 0.01, "5B": 0.02}})
    owed = sum(o.amount_rao for o in obligations)
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)

    class Asked(FakeDelaySigner):
        composed = 0

        async def inner_call(self, transfers):
            self.composed += 1
            return await super().inner_call(transfers)

    signer = Asked()
    receipt = _delay_pass(obligations, payer_journal, chain, config=config, signer=signer, watch=reading(config))
    assert receipt["stopped"].startswith("nothing more is announced: ") and why in receipt["stopped"]
    # Refused before a batch is composed: the signer is asked for no call, and the refusal is said once.
    assert signer.composed == 0 and receipt["stopped"].count("nothing more is announced") == 1
    assert f"2 transfer(s), {owed} rao, are not announced; their obligations stay due" in receipt["stopped"]
    assert "run it by hand, then run the pass again" in receipt["stopped"]
    assert why in receipt["watch"]["refusal"] and receipt["watch"]["refusal"] in receipt["stopped"]
    # Nothing was signed, sent or reserved: the plan is whole for the next pass.
    assert chain.submitted == [] and signer.signed == [] and chain.announcements == []
    assert payer_journal.batches() == [] and payer_journal.in_flight_rao() == 0
    assert receipt["batches"] == [] and receipt["planned"]["rao"] == owed
    from reliquary.ledger.cli import render_payout

    assert f"; nothing is announced: {receipt['watch']['refusal']}" in render_payout(receipt)
    again = _delay_pass(obligations, payer_journal, chain, config=config)
    assert again["stopped"] is None and again["watch"]["refusal"] is None and _sent(chain) == [("announce", 0)]


def test_a_pass_removes_and_executes_whatever_the_watch_says_and_announces_nothing_without_it(payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    everything, config, (listed, listed_key), (late, _) = _two_announced(payer_journal, chain)
    paid = payer_journal.batch(listed)["transfers"][0]["amount_rao"]
    receipt = _delay_pass(everything, payer_journal, chain, config=config, published_announcements={listed_key},
                          watch=None)
    # What stood a day, listed in time, is executed; what no receipt listed in time is removed. Neither is a
    # new announcement. What became due is not announced.
    assert _sent(chain) == [("announce", 0), ("announce", 1), ("execute", 2), ("withdraw", 3)]
    assert [(b["batch_id"], b["state"]) for b in receipt["batches"]] == [
        (listed, po.BATCH_FINALIZED), (late, po.BATCH_WITHDRAWN)]
    assert receipt["paid"]["rao"] == paid and chain.stake == 10**12 - paid and chain.announcements == []
    assert receipt["stopped"].startswith("nothing more is announced: the announcement watch's last observation "
                                         "was not read")
    assert "1 transfer(s)" in receipt["stopped"] and receipt["planned"]["transfers"] == 1
    # Once the watch watches again, the next pass announces what waited, and what the removal freed.
    after = _delay_pass(everything, payer_journal, chain, config=config, now=NOW + 60)
    assert after["stopped"] is None and [b["state"] for b in after["batches"]] == [po.BATCH_ANNOUNCED] * 2
    assert _sent(chain)[4:] == [("announce", 4), ("announce", 5)]


def test_a_watch_that_goes_stale_while_a_pass_announces_stops_its_next_announcement(payer_journal):
    config = _config(payer=PAYER, payer_delay=DAY_BLOCKS, batch_size=1)
    obligations = _ledger({PAID: {"5A": 0.01, "5B": 0.02, "5C": 0.03}})
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    clock = SimpleNamespace(t=NOW)          # the host's wall clock; its boot clock goes on with it

    class Slow(FakeDelaySigner):
        async def sign_announcement(self, *args, **kwargs):
            clock.t += 45.0                 # each announcement takes the signing service three quarters of a minute
            return await super().sign_announcement(*args, **kwargs)

    async def sleep(seconds):
        clock.t += seconds
        chain.head += 5

    # Read a minute and a half short of three hours old: it holds for the first two announcements, by the
    # time the pass has taken, not for the third.
    watch = _watching(config, age=3 * 3600.0 - 90.0)
    receipt = asyncio.run(po.run_pass(
        obligations, journal=payer_journal, chain=chain, config=config, collector_tasks=(PAID,), pass_day=PASS_DAY,
        terms=TERMS, now=NOW, execute=True, signer=Slow(), auto_confirm_rao=10**12, clock=lambda: clock.t,
        sleep=sleep, published_announcements=_EveryAnnouncement(), watch=watch, timer=lambda: clock.t - NOW))
    assert _sent(chain) == [("announce", 0), ("announce", 1)] and len(chain.announcements) == 2
    assert [b["state"] for b in receipt["batches"]] == [po.BATCH_ANNOUNCED] * 2
    assert receipt["stopped"].startswith("nothing more is announced: the announcement watch last observed at "
                                         f"{watch['observation']['at_utc']} (block 20900, run 77): 3.00 hours ago")
    left = [o for o in obligations if o.hotkey == "5C"]
    assert f"1 transfer(s), {left[0].amount_rao} rao, are not announced" in receipt["stopped"]
    assert _states(payer_journal, left) == {} and receipt["confirmed_by"] == "rule"
    # Judged by the time passed since the reading, whatever instant the pass pays for.
    assert receipt["watch"]["read_at"] == NOW
    assert receipt["watch"]["elapsed_seconds"] == receipt["watch"]["wall_elapsed_seconds"] == 90.0
    assert receipt["watch"]["judged_at"] == receipt["watch"]["github_at"] + 90.0
    assert receipt["watch"]["refusal"] in receipt["stopped"]


def _slow_pass(obligations, journal, chain, config, watch, *, began=0.0, composing=0.0, reserving=0.0,
               preparing=0.0, signing=0.0, wall=None, boot=0.0, signer=None):
    """An unattended pass that starts ``began`` seconds after ``watch`` was read. Both of the host's clocks then
    go on together: ``composing`` seconds each time the signer composes a batch's call, ``reserving`` each time
    the journal reserves a batch, ``preparing`` each time the signer composes an announcement ahead (``signer``:
    one that does), ``signing`` each time it signs one. ``wall``: once the first announcement is signed, the
    wall clock alone is that many seconds off. ``boot``: at each signature the boot clock alone moves that many
    seconds. Returns the receipt and the signer."""
    time_ = SimpleNamespace(t=float(began), wall=0.0, boot=0.0)
    base = signer or FakeDelaySigner

    class Slow(base):
        async def inner_call(self, transfers):
            time_.t += composing
            return await super().inner_call(transfers)

        async def sign_announcement(self, *args, **kwargs):
            time_.t += signing
            time_.wall = time_.wall if wall is None else wall
            time_.boot += boot
            return await super().sign_announcement(*args, **kwargs)

    if hasattr(base, "prepare_announcement"):
        async def prepare_announcement(self, call_hash):
            await base.prepare_announcement(self, call_hash)
            time_.t += preparing

        Slow.prepare_announcement = prepare_announcement

    async def sleep(seconds):
        time_.t += seconds
        chain.head += 5

    reserve = journal.reserve

    def reserved(*args, **kwargs):
        done = reserve(*args, **kwargs)
        time_.t += reserving
        return done

    journal.reserve = reserved
    signer = Slow()
    try:
        receipt = asyncio.run(po.run_pass(
            obligations, journal=journal, chain=chain, config=config, collector_tasks=(PAID,), pass_day=PASS_DAY,
            terms=TERMS, now=NOW, execute=True, signer=signer, auto_confirm_rao=10**12,
            clock=lambda: NOW + time_.t + time_.wall, sleep=sleep, published_announcements=_EveryAnnouncement(),
            watch=watch, timer=lambda: time_.t + time_.boot))
    finally:
        del journal.reserve
    return receipt, signer


@pytest.mark.parametrize(("composing", "announced"), [(100.0, 0), (50.0, 1), (40.0, 2), (0.0, 3)])
def test_a_watch_that_goes_stale_while_a_batch_is_composed_leaves_it_neither_reserved_nor_signed(
        payer_journal, composing, announced):
    config = _config(payer=PAYER, payer_delay=DAY_BLOCKS, batch_size=1)
    obligations = _ledger({PAID: {"5A": 0.01, "5B": 0.02, "5C": 0.03}})
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    # Read a minute and a half short of three hours old. Each batch's call takes the signer ``composing``
    # seconds to compose: the observation is young when the pass turns to a batch, and may not be once the
    # batch is composed.
    watch = _watching(config, age=3 * 3600.0 - 90.0)
    receipt, signer = _slow_pass(obligations, payer_journal, chain, config, watch, composing=composing)
    # Only what was judged under a fresh observation, once composed, was reserved, signed and sent.
    assert _sent(chain) == [("announce", n) for n in range(announced)]
    assert len(signer.signed) == len(chain.announcements) == len(payer_journal.batches()) == announced
    assert [b["state"] for b in receipt["batches"]] == [po.BATCH_ANNOUNCED] * announced
    kept = sum(t["amount_rao"] for b in payer_journal.batches() for t in b["transfers"])
    assert payer_journal.in_flight_rao() == kept
    if announced == 3:
        assert receipt["stopped"] is None and receipt["watch"]["refusal"] is None
        return
    owed = sum(o.amount_rao for o in obligations)
    assert receipt["stopped"].startswith("nothing more is announced: the announcement watch last observed at "
                                         f"{watch['observation']['at_utc']} (block 20900, run 77): 3.0")
    # The batch that was composed is among what is not announced, and its obligations stay due.
    assert (f"{3 - announced} transfer(s), {owed - kept} rao, are not announced; their obligations stay due"
            in receipt["stopped"])
    assert len(_states(payer_journal, obligations)) == announced
    assert receipt["watch"]["elapsed_seconds"] == composing * (announced + 1) >= 90.0
    assert receipt["watch"]["refusal"] in receipt["stopped"]
    # The next pass, under a watch that watches, announces what was left.
    chain.head += 5
    again = _delay_pass(obligations, payer_journal, chain, config=config, auto_confirm_rao=10**12, confirm=None,
                        plan=None)
    assert again["stopped"] is None and len(chain.announcements) == 3


def test_a_run_created_inside_the_window_when_read_and_outside_it_during_the_pass_announces_nothing_more(
        payer_journal):
    config = _config(payer=PAYER, payer_delay=DAY_BLOCKS, batch_size=1)
    obligations = _ledger({PAID: {"5A": 0.01, "5B": 0.02, "5C": 0.03}})
    owed = sum(o.amount_rao for o in obligations)
    created = watch_proof._utc(NOW - 3 * 3600.0 + 60.0)
    # The run was created 2 h 59 before the reading; its step ended ten minutes before it.
    watch = _watching(config, run_created_at=created)
    said = f"(block 20900, run 77) in a run created at {created}: "
    # A minute passes between the reading and the pass's first announcement: the run is three hours old.
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    receipt, signer = _slow_pass(obligations, payer_journal, chain, config, watch, began=60.0)
    assert chain.submitted == [] and signer.signed == [] and payer_journal.batches() == []
    assert said + "3.00 hours ago, not less than 3 hours" in receipt["stopped"]
    assert f"3 transfer(s), {owed} rao, are not announced; their obligations stay due" in receipt["stopped"]
    # Run at once, the pass announces. Each signature takes half a minute: after two, the run is three hours
    # old, and the third batch is not announced. The step that observed is fifty minutes old by then.
    receipt, signer = _slow_pass(obligations, payer_journal, chain, config, watch, signing=30.0)
    assert _sent(chain) == [("announce", 0), ("announce", 1)] and len(signer.signed) == 2
    assert said + "3.00 hours ago, not less than 3 hours" in receipt["stopped"]
    assert "1 transfer(s)" in receipt["stopped"] and receipt["watch"]["elapsed_seconds"] == 60.0
    assert receipt["watch"]["judged_at"] - watch["observation"]["at"] == 660.0
    # A second short of three hours less the margin, the last one is announced.
    chain.head += 5
    receipt, signer = _slow_pass(obligations, payer_journal, chain, config, watch, began=57.0)
    assert receipt["stopped"] is None and _sent(chain)[2:] == [("announce", 2)] and len(chain.announcements) == 3


@pytest.mark.parametrize(("wall", "announced", "why"), [
    (0.9, 3, None),                 # within the tolerance, either way: the pass goes on
    (-0.9, 3, None),
    (1.1, 1, "5.0 s passed since the announcement watch was read on this host's monotonic clock and 6.1 s on its "
             "wall clock: they differ by more than 1 s"),
    (-1.1, 1, "and 3.9 s on its wall clock: they differ by more than 1 s"),
    (4 * 3600.0, 1, "and 14405.0 s on its wall clock: they differ by more than 1 s"),
    (-3600.0, 1, "is not known on this host's wall clock (-3595.0; 5.0 s on its monotonic clock): the clock went "
                 "back"),
])
def test_a_wall_clock_set_during_a_pass_by_more_than_a_second_stops_its_announcements(
        payer_journal, wall, announced, why):
    config = _config(payer=PAYER, payer_delay=DAY_BLOCKS, batch_size=1)
    obligations = _ledger({PAID: {"5A": 0.01, "5B": 0.02, "5C": 0.03}})
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    # Each signature takes five seconds on both clocks. Once the first is made, the wall clock alone is set.
    receipt, signer = _slow_pass(obligations, payer_journal, chain, config, _watching(config), signing=5.0,
                                 wall=wall)
    assert _sent(chain) == [("announce", n) for n in range(announced)] and len(signer.signed) == announced
    assert len(payer_journal.batches()) == announced
    # The age is counted on the boot clock alone, whatever the wall clock reads. The last judgment: before the
    # third signature when nothing stopped the pass, after the last one made when something did.
    judged = 5.0 * (announced - (why is None))
    assert receipt["watch"]["elapsed_seconds"] == judged and receipt["watch"]["judged_at"] == NOW + judged
    assert receipt["watch"]["wall_elapsed_seconds"] == pytest.approx(judged + wall, abs=1e-5)
    if why is None:
        assert receipt["stopped"] is None and receipt["watch"]["refusal"] is None
        return
    assert receipt["stopped"].startswith("nothing more is announced: ") and why in receipt["stopped"]
    assert "Nothing more is announced in this pass; the next one reads GitHub again" in receipt["stopped"]
    assert "2 transfer(s)" in receipt["stopped"] and receipt["watch"]["refusal"] in receipt["stopped"]
    # The next pass reads GitHub again, and announces what was left.
    chain.head += 5
    again, _ = _slow_pass(obligations, payer_journal, chain, config, _watching(config))
    assert again["stopped"] is None and len(chain.announcements) == 3


@pytest.mark.parametrize(("times", "announced", "why"), [
    # The boot clock reads less than when the pass last judged: it went back.
    ({"began": 30.0, "boot": -10.0}, 1, "this host's monotonic clock went back: 20.0 s after the announcement "
                                        "watch was read, and 30.0 s when this pass last judged it. Nothing more "
                                        "is announced in this pass; the next one reads GitHub again"),
    # It reads before the reading itself.
    ({"boot": -10.0}, 1, "is not known on this host's monotonic clock (-10.0)"),
    # It went on less than the wall clock did (a clock that does not count a suspension, or one that was set).
    ({"signing": 5.0, "boot": -1.1}, 1, "3.9 s passed since the announcement watch was read on this host's "
                                        "monotonic clock and 5.0 s on its wall clock: they differ by more than 1 s"),
    ({"signing": 5.0, "boot": -0.9}, 2, "8.2 s passed since the announcement watch was read on this host's "
                                        "monotonic clock and 10.0 s on its wall clock: they differ by more than 1 s"),
    # The machine stood still four hours between the reading and the pass: both clocks say so, and what was
    # read is too old.
    ({"began": 4 * 3600.0}, 0, "(block 20900, run 77): 4.17 hours ago, not less than 3 hours less a margin of 2 s"),
    # ... or between two announcements.
    ({"signing": 4 * 3600.0}, 1, "(block 20900, run 77): 4.17 hours ago, not less than 3 hours less a margin of "
                                 "2 s"),
])
def test_a_boot_clock_that_went_back_or_a_machine_that_stood_still_stops_the_announcements(
        payer_journal, times, announced, why):
    config = _config(payer=PAYER, payer_delay=DAY_BLOCKS, batch_size=1)
    obligations = _ledger({PAID: {"5A": 0.01, "5B": 0.02, "5C": 0.03}})
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    receipt, signer = _slow_pass(obligations, payer_journal, chain, config, _watching(config), **times)
    assert _sent(chain) == [("announce", n) for n in range(announced)] and len(signer.signed) == announced
    assert len(payer_journal.batches()) == announced
    assert receipt["stopped"].startswith("nothing more is announced: ") and why in receipt["stopped"]
    assert f"{3 - announced} transfer(s)" in receipt["stopped"]


def test_a_pass_handed_no_clock_counts_the_time_since_the_reading_on_the_hosts_boot_clock():
    assert inspect.signature(po._pass).parameters["timer"].default is watch_proof.boot_clock
    # run_pass hands on what it is given: it has no clock of its own.
    assert "timer" not in inspect.signature(po.run_pass).parameters


@pytest.mark.parametrize(("reserving", "preparing", "announced"), [
    (2.0, 0.0, 0),              # the reservation takes two seconds: the proof had one to live
    (0.0, 2.0, 0),              # ... or the signer takes them to compose its announcement
    (0.6, 0.6, 0),              # ... or both do, together
    (0.5, 0.4, 1),              # under a second together: the first signature is asked for in time
])
def test_a_proof_that_expires_once_the_batch_is_reserved_releases_it_and_asks_for_no_signature(
        payer_journal, reserving, preparing, announced):
    config = _config(payer=PAYER, payer_delay=DAY_BLOCKS, batch_size=1)
    obligations = _ledger({PAID: {"5A": 0.01, "5B": 0.02}})
    owed = sum(o.amount_rao for o in obligations)
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    asked = []

    class Prepared(FakeDelaySigner):
        """A signer that composes its announcement ahead, as the wallet's and the signing service's do."""

        async def prepare_announcement(self, call_hash):
            asked.append(("prepare", call_hash))

        async def sign_announcement(self, call_hash, **kwargs):
            asked.append(("sign", call_hash))
            return await super().sign_announcement(call_hash, **kwargs)

    # Read three seconds short of three hours old: with the margin of two, the proof has one second to live
    # when the first batch is about to be reserved.
    watch = _watching(config, age=3 * 3600.0 - 3.0)
    receipt, signer = _slow_pass(obligations, payer_journal, chain, config, watch, reserving=reserving,
                                 preparing=preparing, signer=Prepared)
    # Each batch's announcement is composed ahead. A signature is asked for only while the proof stands.
    assert [what for what, _ in asked] == ["prepare", "sign"] * announced + ["prepare"]
    assert len({call_hash for _, call_hash in asked}) == announced + 1
    assert len(signer.signed) == len(chain.submitted) == len(chain.announcements) == announced
    batches = payer_journal.batches()
    assert sorted(b["state"] for b in batches) == [po.BATCH_ANNOUNCED] * announced + [po.BATCH_EXPIRED]
    (expired,) = [b for b in batches if b["state"] == po.BATCH_EXPIRED]
    said = (f"the announcement watch last observed at {watch['observation']['at_utc']} (block 20900, run 77): "
            "3.00 hours ago, not less than 3 hours less a margin of 2 s")
    assert expired["detail"] == ("never signed: the watch's proof expired after the batch was reserved, before "
                                 f"its signature was asked for ({said})")
    assert expired["nonce"] is None and expired["extrinsic_hash"] is None and expired["call_hash"] is None
    # Released in the journal: its obligations are due again, under no batch, and nothing of it is in flight.
    released = [o for o in obligations if any(o.obligation_id in t["obligation_ids"] for t in expired["transfers"])]
    assert len(released) == 1 and set(_states(payer_journal, released).values()) == {ob.DUE}
    kept = sum(t["amount_rao"] for b in batches if b is not expired for t in b["transfers"])
    assert payer_journal.in_flight_rao() == kept == (owed - released[0].amount_rao if announced else 0)
    # The receipt lists it with the reason, and says why the pass stopped.
    listed = {b["batch_id"]: b for b in receipt["batches"]}
    assert set(listed) == {b["batch_id"] for b in batches}
    assert (listed[expired["batch_id"]]["state"], listed[expired["batch_id"]]["detail"]) == (
        po.BATCH_EXPIRED, expired["detail"])
    assert receipt["watch"]["refusal"] == said
    assert receipt["stopped"].startswith(f"nothing more is announced: {said}. ")
    assert f"{2 - announced} transfer(s), {owed - kept} rao, are not announced" in receipt["stopped"]
    assert receipt["stopped"].endswith(f". Then: batch {expired['batch_id']} was reserved and never signed: it is "
                                       "released (expired), and its obligations are due again")
    # verify-receipts takes that receipt as it is. The released batch shows no payment and no announcement, in the
    # receipt and in its line of the index: it counts as neither, and nothing of it is looked for on the chain.
    from reliquary.ledger import receipts as rc
    from reliquary.ledger import verify

    shown = listed[expired["batch_id"]]
    assert shown.get("announcement") is None and shown.get("extrinsic_hash") is None
    assert shown.get("block_number") is None and len(shown["transfers"]) == 1
    line = rc.index_entry(receipt, "reliquary/public/payouts/transfers/2026-12-05/receipt.json")
    assert verify.check_receipt(receipt, line) == []
    assert (line["rao"], line["transfers"], line["paid_batches"]) == (0, 0, [])
    assert len(line["announced_batches"]) == len(rc.shown_calls(receipt)) == announced
    assert rc.paid_hashes(receipt) == [] and receipt["paid"]["rao"] == 0
    looked_for = verify._extrinsics(receipt)
    assert not any(expired["batch_id"] in what for what, _, _ in looked_for)

    async def blocks(number):
        return {str(digest).lower() for digest, _ in chain.blocks.get(number, [])}

    verdict = asyncio.run(verify.verify(rc.merge_index(None, [line]), {line["key"]: receipt}, blocks=blocks))
    assert verdict.problems == [] and verdict.unread == [] and verdict.receipts == 1
    assert (verdict.paid_batches, verdict.announced_batches) == (0, announced)
    assert verdict.extrinsics_found == len(looked_for)
    # The next pass, under a watch that watches, announces them under new batches. The expired one stays as it is.
    chain.head += 5
    again, _ = _slow_pass(obligations, payer_journal, chain, config, _watching(config), signer=Prepared)
    assert again["stopped"] is None and len(chain.announcements) == 2
    assert sorted(b["state"] for b in payer_journal.batches()) == [po.BATCH_ANNOUNCED] * 2 + [po.BATCH_EXPIRED]
    assert payer_journal.batch(expired["batch_id"]) == expired


def test_a_dry_run_says_what_the_watch_refuses_and_plans_all_the_same(payer_journal):
    config = _config(payer=PAYER, payer_delay=DAY_BLOCKS)
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    receipt = _delay_pass(obligations, payer_journal, chain, config=config, execute=False, watch=_unread(config))
    assert receipt["stopped"] is None and receipt["planned"]["transfers"] == 1 and chain.submitted == []
    assert receipt["watch"]["observation"] is None and receipt["watch"]["error"] == "HTTP 403 rate limit exceeded"
    from reliquary.ledger.cli import render_payout

    assert ("  announcement watch: no observation read; nothing is announced: the announcement watch's runs could "
            "not be read on GitHub: HTTP 403 rate limit exceeded") in render_payout(receipt).splitlines()


def test_a_payer_with_no_delay_and_the_collector_itself_ask_nothing_of_the_watch(journal, tmp_path):
    obligations = _ledger({PAID: {"5A": 0.01}})
    direct = _pass(obligations, journal, FakeChain(stake_rao=10**12, owners=OWNERS), watch=None)
    assert direct["stopped"] is None and direct["paid"]["transfers"] == 1 and direct["watch"] is None
    handle = po.Journal(tmp_path / "payer.sqlite")
    handle.initialise(collector_coldkey=COLLECTOR, netuid=81, nonce=0, reason="a first journal", payer=PAYER)
    try:
        proxied = _proxy_pass(obligations, handle, ProxyChain(stake_rao=10**12, owners=OWNERS), watch=None)
    finally:
        handle.close()
    assert proxied["stopped"] is None and proxied["paid"]["transfers"] == 1 and proxied["watch"] is None
    from reliquary.ledger.cli import render_payout

    assert "announcement watch" not in render_payout(direct) + render_payout(proxied)


def _pay_command(tmp_path, monkeypatch, chain, *, announced):
    """``reliquary ledger pay`` over one archive, a fake chain and a payer's journal: (the cli module, its
    arguments for a dry run with the payer named)."""
    _registry_view(monkeypatch)
    folder = tmp_path / "archives" / PAID
    folder.mkdir(parents=True)
    doc = {"task_id": PAID, "job_id": PAID, "work_period": WORK, "rewards_by_hotkey": {"5A": 0.01}, "cap": 0.5,
           "budget": 0.5, "max_price_per_token": 1e-8, "settled_at": cp.period_end(WORK) + 600}
    (folder / f"{WORK:010d}-{WORK + 1:010d}.json").write_text(json.dumps(doc))
    cli, _ = _fake_cli_chain(monkeypatch, chain)
    journal = tmp_path / "journal.sqlite"
    handle = po.Journal(journal)
    handle.initialise(collector_coldkey=COLLECTOR, netuid=81, nonce=0, reason="a first journal", payer=PAYER)
    if announced:
        _announced(handle, chain)
    handle.close()
    return cli, ["pay", "--collector-coldkey", COLLECTOR, "--collector-hotkey", COLLECTOR_HOT, "--journal",
                 str(journal), "--receipts", str(tmp_path / "receipts"), "--archives", str(tmp_path / "archives"),
                 "--assume-collector", PAID, "--as-of", "2026-11-28T12:05:00", "--payer", PAYER]


def test_ledger_pay_reads_the_watch_for_a_payer_with_a_delay_and_hands_it_to_the_pass(tmp_path, monkeypatch):
    import time
    from unittest.mock import AsyncMock

    from typer.testing import CliRunner

    from reliquary.ledger import receipts as rc

    cli, args = _pay_command(tmp_path, monkeypatch, DelayChain(stake_rao=10**12, owners=OWNERS), announced=True)
    monkeypatch.setattr(rc, "published_announcements", AsyncMock(return_value=set()))
    config = _config(payer=PAYER, payer_delay=DAY_BLOCKS)
    before = time.time()
    # Read on the host's own clocks, by the reading itself: the command hands it no time and no clock, neither
    # the instant the pass pays for nor one it read before the reading had a thread to run in.
    read = AsyncMock(side_effect=lambda: {**_watching(config, time.time()), "monotonic_at": watch_proof.boot_clock()})
    monkeypatch.setattr(watch_proof, "read", read)
    result = CliRunner().invoke(cli.ledger_app, args + ["--payer-delay", str(DAY_BLOCKS)])
    assert result.exit_code == 0, result.output
    # Read once.
    (asked,) = read.await_args_list
    assert asked.args == () and asked.kwargs == {}
    (path,) = (tmp_path / "receipts").glob("payout-2026-11-28-dry-run-*.json")
    kept = json.loads(path.read_text())["watch"]
    assert before <= kept["read_at"] <= time.time() and kept["refusal"] is None
    assert kept["observation"]["run_id"] == 77
    assert "announcement watch: observed at " in result.output and "nothing is announced" not in result.output
    # A reading that failed is handed over as it is: the dry run says what an execution would refuse.
    path.unlink()
    read.side_effect = lambda: {"read_at": time.time(), "source": [], "observation": None,
                                "error": "HTTP 503 Unavailable"}
    refused = CliRunner().invoke(cli.ledger_app, args + ["--payer-delay", str(DAY_BLOCKS)])
    assert refused.exit_code == 0, refused.output
    assert ("announcement watch: no observation read; nothing is announced: the announcement watch's runs could "
            "not be read on GitHub: HTTP 503 Unavailable") in " ".join(refused.output.split())


def test_ledger_pay_reads_no_watch_for_a_payer_with_no_delay(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock

    from typer.testing import CliRunner

    cli, args = _pay_command(tmp_path, monkeypatch, ProxyChain(stake_rao=10**12, owners=OWNERS), announced=False)
    read = AsyncMock(side_effect=AssertionError("a payer with no delay announces nothing"))
    monkeypatch.setattr(watch_proof, "read", read)
    result = CliRunner().invoke(cli.ledger_app, args)
    assert result.exit_code == 0, result.output
    read.assert_not_awaited()
    (path,) = (tmp_path / "receipts").glob("payout-2026-11-28-dry-run-*.json")
    assert json.loads(path.read_text())["watch"] is None and "announcement watch" not in result.output


# -- an announcement of a batch's call that this journal did not make ---------------------------------------------


def _doubled(journal, chain, *, later=50, rewards=None):
    """Obligations announced by a pass in one batch, then the same call announced again ``later`` blocks after,
    outside the journal (the payer's nonce as the journal expects it: a journal re-aligned since, or its own
    defect): (the obligations, the batch, the journal's block, the other one)."""
    obligations = _ledger({PAID: rewards or {"5A": 0.01}})
    _delay_pass(obligations, journal, chain)
    (batch,) = journal.batches()
    chain.head += later
    chain.announcements.append({"real": COLLECTOR, "call_hash": batch["call_hash"], "height": chain.head})
    return obligations, batch, batch["announced_block"], chain.head


def test_the_copies_of_an_announcement_and_those_the_journal_did_not_make():
    held = [{"real": COLLECTOR, "call_hash": "0xAB", "height": 30}, {"real": COLLECTOR, "call_hash": "0xab", "height": 10},
            {"real": "5Another", "call_hash": "0xab", "height": 11}, {"real": COLLECTOR, "call_hash": "0xcd", "height": 12}]
    batch = {"call_hash": "0xab", "announced_block": 10}
    assert po.announcement_copies(batch, held, collector_coldkey=COLLECTOR) == [10, 30]
    assert po.announcement_copies(batch, [], collector_coldkey=COLLECTOR) == []
    assert po.copies_not_made(batch, [10, 30]) == [30] and po.copies_not_made(batch, [10]) == []
    # The journal's own announcement gone, and the same call standing in another block: not the journal's.
    assert po.copies_not_made(batch, [30]) == [30] and po.copies_not_made(batch, [9, 10]) == [9]
    assert po.copies_not_made(batch, []) == []
    # At most one announcement in the journal's own block is its own: a second one there is not.
    assert po.copies_not_made(batch, [10, 10]) == [10] and po.copies_not_made(batch, [10, 10, 10]) == [10, 10]
    assert po.copies_not_made(batch, [10, 10, 30]) == [10, 30]
    # Which it is: a duplicate while the journal's own stands among them, a replacement once it does not.
    assert po.copy_kind(batch, [10, 30]) == "duplicate" == po.COPY_DUPLICATE
    assert po.copy_kind(batch, [9, 10, 30]) == po.copy_kind(batch, [10, 10]) == "duplicate"
    assert po.copy_kind(batch, [30]) == "replacement" == po.COPY_REPLACEMENT
    assert po.copy_kind(batch, [9, 30]) == "replacement"
    assert po.copy_kind(batch, [10]) is None and po.copy_kind(batch, []) is None
    # A batch whose block the journal does not hold: no copy is attached to it, the oldest no more than another.
    blockless = {"call_hash": "0xab", "announced_block": None}
    assert po.announced_in(batch) == 10 and po.announced_in(blockless) is None
    assert po.announced_in({"call_hash": "0xab"}) is None and po.announced_in({**blockless, "history": []}) is None
    assert po.copies_not_made(blockless, [10, 30, 40]) == [10, 30, 40]
    assert po.copies_not_made({"call_hash": "0xab"}, [10]) == [10]
    assert po.copy_kind(blockless, [10, 30]) == po.copy_kind(blockless, [10]) == "undetermined"
    assert po.COPY_UNDETERMINED == "undetermined" and po.copy_kind(blockless, []) is None
    # ... unless its log keeps the block its announcement extrinsic landed in: the copy there is its own.
    logged = {**blockless, "history": [
        {"stage": "announce", "outcome": "expired", "block_number": 8},
        {"stage": "announce", "outcome": "landed", "block_number": None},
        {"stage": "announce", "outcome": "landed", "block_number": 10},
        {"stage": "execute", "outcome": "refused", "block_number": 77}]}
    assert po.announced_in(logged) == 10 and po.announced_in({**logged, "announced_block": 12}) == 12
    assert po.copies_not_made(logged, [10, 30]) == [30] and po.copy_kind(logged, [10]) is None
    assert po.copy_kind(logged, [10, 30]) == "duplicate" and po.copy_kind(logged, [30]) == "replacement"


@pytest.mark.parametrize("later", [50, DAY_BLOCKS + 50])
def test_a_call_announced_twice_is_removed_at_once_with_every_copy_and_its_batch_waits_on_a_person(payer_journal,
                                                                                                     later):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations, batch, own, copy = _doubled(payer_journal, chain, later=later)
    # A dry run says what the pass would do, and marks nothing.
    preview = _delay_pass(obligations, payer_journal, chain, execute=False)
    assert preview["announced"][0]["status"] == po.ANNOUNCEMENT_WITHDRAW and _sent(chain) == [("announce", 0)]
    assert not payer_journal.batches()[0]["withdraw"] and not payer_journal.batches()[0]["suspend"]
    receipt = _delay_pass(obligations, payer_journal, chain)
    # Young or past its delay, it is removed now and never executed: nothing left the collector's stake.
    assert _sent(chain) == [("announce", 0), ("withdraw", 1)] and chain.announcements == []
    assert chain.stake == 10**12 and receipt["paid"]["rao"] == 0
    assert receipt["foreign_copies"] == [{"batch_id": batch["batch_id"], "call_hash": batch["call_hash"],
                                          "kind": "duplicate", "announced_block": own,
                                          "standing_blocks": [own, copy], "not_made_blocks": [copy]}]
    (item,) = receipt["announced"]
    assert item["status"] == po.ANNOUNCEMENT_WITHDRAW
    assert (f"a duplicate: its call stands announced 2 time(s) at finalized block {copy}, in block(s) {own}, "
            f"{copy}, and this journal announced it once, in block {own}") in item["detail"]
    assert "replacement" not in item["detail"]
    # The alert: the pass stops, and says which batch and which block.
    assert (f"1 announced batch(es) stand on the chain in a block this journal did not announce them in: batch "
            f"{batch['batch_id']} (call {batch['call_hash']}, announced again, in block(s) {copy})"
            ) in receipt["stopped"]
    assert "Every copy is removed now" in receipt["stopped"]
    # The removal is final and no copy stands at a finalized block: the batch is suspended, not released.
    (entry,) = receipt["batches"]
    assert entry["state"] == po.BATCH_SUSPENDED
    assert f"no announcement of its call stands at finalized block {chain.head}" in entry["detail"]
    # What it publishes of the announcement: the journal's own block, and the finalized block every copy was
    # read gone at, from the pass that suspends it.
    assert (entry["announcement"]["announced_block"], entry["announcement"]["gone_block"]) == (own, chain.head)
    (kept,) = payer_journal.batches()
    assert (kept["state"], kept["gone_block"]) == (po.BATCH_SUSPENDED, chain.head) and kept["suspend"] == kept["withdraw"]
    assert set(_states(payer_journal, obligations).values()) == {ob.RESERVED}
    # The next passes stop on nothing, announce nothing for it, and say it each time.
    for _ in range(2):
        after = _delay_pass(obligations, payer_journal, chain)
        assert after["stopped"] is None and _sent(chain) == [("announce", 0), ("withdraw", 1)]
        assert after["suspended_batches"] == [{"batch_id": batch["batch_id"], "call_hash": batch["call_hash"],
                                               "transfers": 1, "rao": obligations[0].amount_rao,
                                               "why": kept["suspend"], "gone_block": kept["gone_block"]}]
        assert after["planned"]["rao"] == 0 and after["foreign_copies"] == []
    assert set(_states(payer_journal, obligations).values()) == {ob.RESERVED}


def test_a_batch_whose_own_announcement_left_and_whose_call_stands_in_another_block_is_removed_too(payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations = _ledger({PAID: {"5A": 0.01}})
    _delay_pass(obligations, payer_journal, chain)
    (batch,) = payer_journal.batches()
    own = batch["announced_block"]
    # The one the journal made is gone from the chain; the same call stands, announced 40 blocks later.
    chain.announcements[0]["height"] = own + 40
    chain.head = own + DAY_BLOCKS + 10       # past the journal's delay, not past the copy's
    receipt = _delay_pass(obligations, payer_journal, chain)
    assert receipt["foreign_copies"] == [{"batch_id": batch["batch_id"], "call_hash": batch["call_hash"],
                                          "kind": "replacement", "announced_block": own,
                                          "standing_blocks": [own + 40], "not_made_blocks": [own + 40]}]
    # It is not waited for as if it were the journal's: removed, suspended, nothing paid.
    assert _sent(chain) == [("announce", 0), ("withdraw", 1)] and chain.announcements == []
    assert [b["state"] for b in receipt["batches"]] == [po.BATCH_SUSPENDED] and chain.stake == 10**12
    assert set(_states(payer_journal, obligations).values()) == {ob.RESERVED}
    # The reason is its own, not the duplicate's: in the pass's detail, in the alert, and kept with the batch.
    why = (f"a replacement that does not match: its call stands announced at finalized block "
           f"{own + DAY_BLOCKS + 10} in "
           f"block(s) {own + 40}, not in block {own} where this journal announced it. The journal's announcement "
           "is gone, and another of the same call stands in its place, made with the payer's key outside this "
           "journal")
    assert receipt["announced"][0]["detail"] == f"its announcement is to be removed: {why}"
    assert (f"batch {batch['batch_id']} (call {batch['call_hash']}, replaced by an announcement that does not "
            f"match the journal's, in block(s) {own + 40})") in receipt["stopped"]
    assert ", announced again, in block(s)" not in receipt["stopped"] and "a duplicate" not in receipt["stopped"]
    (kept,) = payer_journal.batches()
    assert kept["suspend"] == why
    after = _delay_pass(obligations, payer_journal, chain)
    assert after["stopped"] is None and after["suspended_batches"][0]["why"] == why


def test_a_person_settles_a_suspended_batch_as_paying_nothing_and_only_then_is_it_announced_again(payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations, batch, _, _ = _doubled(payer_journal, chain)
    _delay_pass(obligations, payer_journal, chain)
    assert payer_journal.batches()[0]["state"] == po.BATCH_SUSPENDED
    with pytest.raises(po.PayoutError, match="say what was read"):
        payer_journal.settle_by_hand(batch["batch_id"], landed=False, evidence=" ")
    # As landed, what a person says they read is not enough: the execution that paid is read on the chain.
    with pytest.raises(po.PayoutError, match=r"It landed only if an execution of its call paid its transfers: name "
                                             r"the finalized block of that execution \(reliquary ledger settle "
                                             + batch["batch_id"] + r" --landed --execution-block N\)"):
        payer_journal.settle_by_hand(batch["batch_id"], landed=True, evidence="an execution paid it, block 9")
    assert payer_journal.batches()[0]["state"] == po.BATCH_SUSPENDED
    assert set(_states(payer_journal, obligations).values()) == {ob.RESERVED}
    # As paying nothing, a person's word is not enough either: the journal takes it with what the chain shows.
    with pytest.raises(po.PayoutError, match=r"It paid nothing only if no copy of it stands and no execution of "
                                             r"its call paid: the command reads both on the chain \(reliquary "
                                             r"ledger settle " + batch["batch_id"] + r" --not-landed\)"):
        payer_journal.settle_by_hand(batch["batch_id"], landed=False, evidence="both copies read gone in block 9")
    (kept,) = payer_journal.batches()
    assert kept["state"] == po.BATCH_SUSPENDED and set(_states(payer_journal, obligations).values()) == {ob.RESERVED}
    own, gone = po.announced_in(kept), kept["gone_block"]
    chain.head += 6
    read = asyncio.run(po.settle_on_no_execution(payer_journal, chain, _config(payer=PAYER, payer_delay=DAY_BLOCKS),
                                                 batch["batch_id"], evidence="both copies read gone in block 9"))
    said = (f"at finalized block {chain.head} no announcement of its call stands, and no execution of it paid in "
            f"the {chain.head - own + 1} block(s) read, {own} to {chain.head}: from the first announcement of its "
            f"call (this journal's, in block {own}), past block {gone}, where every copy was read gone")
    assert read == {"batch_id": batch["batch_id"], "call_hash": batch["call_hash"], "announced_block": own,
                    "gone_block": gone, "head": chain.head, "first": own, "older": [],
                    "blocks": chain.head - own + 1, "executions": [], "detail": said}
    # Every block from the journal's announcement to the finalized one was read whole, none skipped.
    assert [int(c.split()[1]) for c in chain.calls if c.startswith("block_read ")] == list(range(own, chain.head + 1))
    (settled,) = payer_journal.batches()
    assert settled["detail"] == (f"{kept['detail']}; settled by hand as paying nothing, on the chain read ({said}): "
                                 "both copies read gone in block 9")
    assert payer_journal.decisions()[-1]["decision"] == "paid nothing"
    after = _delay_pass(obligations, payer_journal, chain)
    assert after["suspended_batches"] == [] and after["stopped"] is None
    assert settled["state"] == po.BATCH_VOID and _sent(chain)[2:] == [("announce", 2)]
    assert set(_states(payer_journal, obligations).values()) == {ob.RESERVED}
    assert len(chain.announcements) == 1
    with pytest.raises(po.PayoutError, match="not waiting on a decision"):
        payer_journal.settle_by_hand(batch["batch_id"], landed=False, evidence="twice")


class _CopyComesBack(DelayChain):
    """A chain where the call is announced again in the block that removes it."""

    def _run(self, signed):
        super()._run(signed)
        if signed.payload.kind == "withdraw":
            self.announcements.append({"real": COLLECTOR, "call_hash": signed.payload.call_hash, "height": self.head})


def test_a_copy_that_still_stands_after_the_removal_leaves_the_batch_to_a_person(payer_journal):
    chain = _CopyComesBack(stake_rao=10**12, owners=OWNERS)
    obligations, batch, _, _ = _doubled(payer_journal, chain)
    receipt = _delay_pass(obligations, payer_journal, chain)
    (entry,) = receipt["batches"]
    assert entry["state"] == po.BATCH_UNKNOWN
    assert (f"yet its call still stands announced at finalized block {chain.head} (block(s) {chain.head}): a person "
            "must read the chain") in entry["detail"]
    assert payer_journal.batches()[0]["state"] == po.BATCH_UNKNOWN
    assert set(_states(payer_journal, obligations).values()) == {ob.RESERVED}
    # No pass read its copies gone: it is not said to have paid nothing, and no read of the chain is asked for
    # that. While a copy stands, any account may execute it: it is removed first.
    held = payer_journal.batches()[0]
    assert po.needs_execution_proof(held) and held["gone_block"] is None
    with pytest.raises(po.PayoutError) as refused:
        payer_journal.settle_by_hand(held["batch_id"], landed=False, evidence="a copy stands at the head")
    assert "no pass has read its announcement gone from the chain" in str(refused.value)
    assert "the command reads both on the chain" not in str(refused.value)
    assert payer_journal.batches()[0]["state"] == po.BATCH_UNKNOWN
    # A batch that waits on a person stops every pass: nothing is sent, a removal included.
    after = _delay_pass(obligations, payer_journal, chain)
    assert "wait on a person" in after["stopped"] and _sent(chain) == [("announce", 0), ("withdraw", 1)]


class _UnreadOnce(DelayChain):
    """A chain whose announcements cannot be read while ``silent`` is set (its blocks can)."""

    silent = False

    async def payer_announcements(self, block):
        if self.silent:
            raise po.ChainReadError("the node did not answer")
        return await super().payer_announcements(block)


def test_a_removal_whose_copies_could_not_be_read_gone_is_settled_by_the_next_pass(payer_journal):
    chain = _UnreadOnce(stake_rao=10**12, owners=OWNERS)
    obligations, batch, _, _ = _doubled(payer_journal, chain)
    # The removal lands; from then on the node does not answer for the payer's announcements.
    run = chain._run

    def then_unread(signed):
        run(signed)
        chain.silent = signed.payload.kind == "withdraw"

    chain._run = then_unread
    receipt = _delay_pass(obligations, payer_journal, chain, wait_seconds=24.0)
    (entry,) = receipt["batches"]
    assert entry["state"] == po.BATCH_UNREADABLE and "could not be read (the node did not answer)" in entry["detail"]
    # Nothing is settled: the batch is still being removed, its obligations reserved.
    assert payer_journal.batches()[0]["state"] == po.BATCH_WITHDRAWING
    assert set(_states(payer_journal, obligations).values()) == {ob.RESERVED}
    chain.silent = False
    after = _delay_pass(obligations, payer_journal, chain)
    assert [(b["batch_id"], b["state"]) for b in after["recovered"]] == [(batch["batch_id"], po.BATCH_SUSPENDED)]
    assert payer_journal.batches()[0]["state"] == po.BATCH_SUSPENDED and _sent(chain) == [("announce", 0), ("withdraw", 1)]
    assert set(_states(payer_journal, obligations).values()) == {ob.RESERVED}


def test_a_journal_that_does_not_know_its_nonce_removes_nothing_and_names_the_collectors_coldkey(payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations, batch, own, copy = _doubled(payer_journal, chain)
    chain.nonce += 1            # the announcement outside the journal spent the payer's nonce
    receipt = _delay_pass(obligations, payer_journal, chain)
    assert _sent(chain) == [("announce", 0)] and len(chain.announcements) == 2
    assert receipt["foreign_copies"][0]["not_made_blocks"] == [copy]
    assert receipt["foreign_copies"][0]["kind"] == "duplicate"
    assert "this journal expects 1" in receipt["stopped"]
    assert "This pass sends nothing: the collector's coldkey rejects the announcement" in receipt["stopped"]
    assert "Every copy is removed now" not in receipt["stopped"]
    # Nothing is sent. Why its obligations are not due again is said in the journal all the same.
    (kept,) = payer_journal.batches()
    assert kept["state"] == po.BATCH_ANNOUNCED and kept["suspend"] == kept["withdraw"]
    assert kept["suspend"].startswith("a duplicate: its call stands announced 2 time(s)")
    assert set(_states(payer_journal, obligations).values()) == {ob.RESERVED}
    # One copy leaves the chain, then another account executes the last one, and its transfers revert. The
    # journal still sends nothing. An execution that failed makes a batch's obligations due again; not this
    # one's: they stay reserved, for a person.
    chain.announcements[:] = [a for a in chain.announcements if a["height"] == own]
    chain.by_another(batch, events=[_executed(_REVERTED), _SUCCESS])
    after = _delay_pass(obligations, payer_journal, chain)
    assert _sent(chain) == [("announce", 0)] and chain.announcements == []
    (gone,) = payer_journal.batches()
    assert gone["state"] == po.BATCH_UNKNOWN and gone["gone_block"] is not None and gone["suspend"] == kept["suspend"]
    assert "its proxied call failed and moved no stake" in gone["detail"]
    assert gone["detail"].endswith(f". It is not settled by this pass ({kept['suspend']}): its obligations stay "
                                   "reserved until a person settles the batch (reliquary ledger settle), as landed "
                                   "only on the execution that paid it")
    assert after["stopped"] is not None and after["recovered"] == []
    assert set(_states(payer_journal, obligations).values()) == {ob.RESERVED}
    assert payer_journal.rows(o.obligation_id for o in obligations)[obligations[0].obligation_id]["attempts"] == 0


def test_a_batch_already_to_be_removed_for_another_reason_is_suspended_when_its_call_is_doubled(payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations, batch, _, _ = _doubled(payer_journal, chain, later=po.PUBLICATION_GRACE_BLOCKS + 5)
    # No published receipt lists it either: late, and doubled. It is suspended, not released.
    receipt = _delay_pass(obligations, payer_journal, chain, published_announcements=set())
    assert [b["state"] for b in receipt["batches"]] == [po.BATCH_SUSPENDED]
    assert "made with the payer's key outside this journal" in payer_journal.batches()[0]["suspend"]
    assert set(_states(payer_journal, obligations).values()) == {ob.RESERVED}


def test_a_removal_for_another_reason_still_makes_its_obligations_due_again(payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations = _announced(payer_journal, chain)
    receipt = _delay_pass(obligations, payer_journal, chain, published_announcements=set())
    assert [b["state"] for b in receipt["batches"]] == [po.BATCH_WITHDRAWN] and receipt["foreign_copies"] == []
    assert payer_journal.batches()[0]["suspend"] is None and receipt["suspended_batches"] == []
    assert set(_states(payer_journal, obligations).values()) == {ob.DUE}


def _command_reads(monkeypatch, chain):
    """The settle command reads ``chain``; returns what it was asked for."""
    from reliquary.ledger import cli

    asked = {}

    async def fake_subtensor(network):
        asked["network"] = network
        return object()

    async def closed(subtensor):
        asked["closed"] = True

    def fake_chain(subtensor, **kwargs):
        asked["chain"] = kwargs
        return chain

    monkeypatch.setattr(cli, "_subtensor", fake_subtensor)
    monkeypatch.setattr(cli, "_payout_chain", fake_chain)
    monkeypatch.setattr("reliquary.infrastructure.chain.close_subtensor", closed)
    return asked


def _plain(result):
    """What a command printed, on one line, as plain words: a terminal that has colours (CI's) puts an error in
    a frame, and each option's name in colours of its own."""
    return " ".join(re.sub(r"[│╭╮╰╯─]", " ", re.sub(r"\x1b\[[0-9;]*m", "", result.output)).split())


def test_a_receipts_text_names_each_suspended_batch_and_the_command_that_settles_it(tmp_path, monkeypatch,
                                                                                    payer_journal):
    from typer.testing import CliRunner

    from reliquary.ledger import cli

    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations, batch, _, _ = _doubled(payer_journal, chain)
    _delay_pass(obligations, payer_journal, chain)
    after = _delay_pass(obligations, payer_journal, chain)
    text = cli.render_payout(after)
    assert (f"  suspended batch {batch['batch_id']} (1 transfer(s), {obligations[0].amount_rao / 10**9:.9f} alpha, "
            f"call {batch['call_hash']}): "
            "removed beside an announcement this journal did not make, no copy left at block "
            f"{payer_journal.batches()[0]['gone_block']}. Its obligations are not announced again until a person "
            f"settles it (reliquary ledger settle {batch['batch_id']} --not-landed, or --landed --execution-block "
            "N on the execution that paid it)") in text
    # The command a person runs. It reads the chain: the journal's own collector, subnet and payer, no hotkey.
    (kept,) = payer_journal.batches()
    own = po.announced_in(kept)
    payer_journal.close()
    asked = _command_reads(monkeypatch, chain)
    command = ["settle", batch["batch_id"], "--not-landed", "--evidence", "both copies read gone", "--journal",
               str(payer_journal.path)]
    # Without the collector's hotkey the chain is not read, and nothing is settled on the person's word.
    refused = CliRunner().invoke(cli.ledger_app, command)
    assert refused.exit_code != 0 and asked == {}
    assert (f"batch {batch['batch_id']} stood announced beside an announcement this journal did not make: it paid "
            "nothing only if the chain shows it too. The command reads the chain as a pass does: name the "
            "collector's hotkey (--collector-hotkey)") in _plain(refused)
    # Nor on fewer blocks than there are from its announcement to the finalized block.
    blocks = chain.head - own + 1
    short = CliRunner().invoke(cli.ledger_app, [*command, "--collector-hotkey", COLLECTOR_HOT, "--scan-blocks",
                                                str(blocks - 1)])
    assert short.exit_code != 0 and asked.pop("closed") is True
    assert f"more than {blocks - 1}. Run the command again with --scan-blocks {blocks}" in _plain(short)
    result = CliRunner().invoke(cli.ledger_app, [*command, "--collector-hotkey", COLLECTOR_HOT, "--scan-blocks",
                                                 str(blocks)])
    assert result.exit_code == 0, result.output
    assert asked == {"network": "archive", "closed": True,
                     "chain": {"netuid": 81, "collector_coldkey": COLLECTOR, "collector_hotkey": COLLECTOR_HOT,
                               "payer": PAYER}}
    assert (f"batch {batch['batch_id']} settled as paying nothing: at finalized block {chain.head} no announcement "
            f"of its call stands, and no execution of it paid in the {chain.head - own + 1} block(s) read, {own} "
            f"to {chain.head}: from the first announcement of its call (this journal's, in block {own}), past "
            f"block {kept['gone_block']}, where every copy was read gone. The next pass announces its transfers "
            "again") in _plain(result)
    reopened = po.Journal(payer_journal.path)
    assert reopened.batches()[0]["state"] == po.BATCH_VOID and reopened.suspended() == []
    reopened.close()


class _Read:
    """What ``checked_removal`` reads: the finalized head, and the payer's announcements there."""

    def __init__(self, head, announcements=(), fail=None):
        self.head, self.announcements, self.fail, self.asked = head, list(announcements), fail, []

    async def finalized_block(self):
        return self.head

    async def payer_announcements(self, block):
        self.asked.append(block)
        if self.fail is not None:
            raise self.fail
        return [dict(a) for a in self.announcements]


def test_a_removal_is_checked_at_a_finalized_block_not_before_it_and_only_for_a_batch_to_suspend():
    removed = po.Inclusion(block_number=500, block_hash="0x01", success=True, events=())
    batch = {"batch_id": "b", "call_hash": "0xab", "announced_block": 100, "suspend": "its call stood twice"}
    config = _config(payer=PAYER, payer_delay=DAY_BLOCKS)

    def check(chain, *, state=po.BATCH_WITHDRAWN, batch=batch, inclusion=removed):
        return asyncio.run(po.checked_removal(batch, chain, config, state, inclusion, "removed in block 500"))

    # Any other resolution, or a batch that is not to be suspended, is returned as it is: nothing is read.
    for other in (po.BATCH_FINALIZED, po.BATCH_UNKNOWN, po.BATCH_PENDING, po.BATCH_ANNOUNCED):
        chain = _Read(600)
        assert check(chain, state=other) == (other, "removed in block 500", None) and chain.asked == []
    chain = _Read(600)
    assert check(chain, batch={**batch, "suspend": None}) == (po.BATCH_WITHDRAWN, "removed in block 500", None)
    assert check(chain, inclusion=None) == (po.BATCH_WITHDRAWN, "removed in block 500", None) and chain.asked == []
    # No copy at a finalized block at or after the removal's: suspended, with the block read.
    for head in (500, 501, 9_000):
        chain = _Read(head, [{"real": COLLECTOR, "call_hash": "0xcd", "height": 400},
                             {"real": "5Another", "call_hash": "0xab", "height": 400}])
        state, detail, block = check(chain)
        assert (state, block, chain.asked) == (po.BATCH_SUSPENDED, head, [head])
        assert detail == (f"removed in block 500; no announcement of its call stands at finalized block {head}. Its "
                          "obligations are not announced again (its call stood twice) until a person settles the "
                          "batch (reliquary ledger settle)")
    # A finalized head before the removal's block says nothing yet; a chain that does not answer, neither.
    state, detail, block = check(_Read(499))
    assert (state, block) == (po.BATCH_UNREADABLE, None) and "the finalized block read (499) is before that removal" in detail
    state, detail, block = check(_Read(600, fail=po.ChainReadError("no answer")))
    assert (state, block) == (po.BATCH_UNREADABLE, None) and "could not be read (no answer)" in detail
    # A copy left, in whatever block: a person.
    state, detail, block = check(_Read(600, [{"real": COLLECTOR, "call_hash": "0xAB", "height": 520}]))
    assert (state, block) == (po.BATCH_UNKNOWN, 600)
    assert "yet its call still stands announced at finalized block 600 (block(s) 520)" in detail


def test_why_a_batch_is_to_be_suspended_is_kept_through_a_later_withdrawal(payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations, batch, _, _ = _doubled(payer_journal, chain)
    chain.on_submit = "reject"                      # the pool refuses the removal
    refused = _delay_pass(obligations, payer_journal, chain)
    assert refused["stopped"] is not None and len(chain.announcements) == 2
    (kept,) = payer_journal.batches()
    assert kept["state"] == po.BATCH_ANNOUNCED and kept["suspend"] and kept["withdraw"]
    # A person asks for the removal too, for a reason of their own: the batch is still to be suspended.
    payer_journal.withdraw(batch["batch_id"], reason="a dispute on 5A's work", by_person=True)
    (again,) = payer_journal.batches()
    assert again["withdraw"] == "a dispute on 5A's work" and again["suspend"] == kept["suspend"]
    chain.on_submit = "include"
    removed = _delay_pass(obligations, payer_journal, chain)
    assert [b["state"] for b in removed["batches"]] == [po.BATCH_SUSPENDED] and chain.announcements == []
    assert set(_states(payer_journal, obligations).values()) == {ob.RESERVED}


# -- a second announcement in the journal's own block ---------------------------------------------------------------


@pytest.mark.parametrize("later", [50, DAY_BLOCKS + 50])
def test_a_second_announcement_in_the_journals_own_block_is_a_duplicate_and_is_never_executed(payer_journal, later):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations = _ledger({PAID: {"5A": 0.01}})
    _delay_pass(obligations, payer_journal, chain)
    (batch,) = payer_journal.batches()
    own = batch["announced_block"]
    # The same call announced twice in one block: the journal made one of the two.
    chain.announcements.append({"real": COLLECTOR, "call_hash": batch["call_hash"], "height": own})
    chain.head += later
    at = chain.head
    receipt = _delay_pass(obligations, payer_journal, chain)
    assert receipt["foreign_copies"] == [{"batch_id": batch["batch_id"], "call_hash": batch["call_hash"],
                                          "kind": "duplicate", "announced_block": own,
                                          "standing_blocks": [own, own], "not_made_blocks": [own]}]
    # Young or past its delay, it is not executed: every copy is removed, and nothing left the collector's stake.
    assert _sent(chain) == [("announce", 0), ("withdraw", 1)] and chain.announcements == []
    assert chain.stake == 10**12 and receipt["paid"]["rao"] == 0
    assert receipt["announced"][0]["detail"] == (
        f"its announcement is to be removed: a duplicate: its call stands announced 2 time(s) at finalized block "
        f"{at}, in block(s) {own}, {own}, and this journal announced it once, in block {own}: block(s) {own} hold "
        "an announcement made with the payer's key outside this journal")
    assert f"(call {batch['call_hash']}, announced again, in block(s) {own})" in receipt["stopped"]
    assert [b["state"] for b in receipt["batches"]] == [po.BATCH_SUSPENDED]
    assert set(_states(payer_journal, obligations).values()) == {ob.RESERVED}


# -- a journal that does not hold the block its announcement was finalized in ------------------------------------------


def _forgets(journal, *, log):
    """The journal's rows no longer hold the block their announcement was finalized in (a journal older than
    that column); ``log``: nor does its log of extrinsics, which keeps their nonces."""
    with journal._transaction() as db:
        db.execute("UPDATE payout_batches SET announced_block=NULL")
        if log:
            db.execute("UPDATE payout_extrinsics SET block_number=NULL, block_hash=NULL")


def test_only_an_announcement_that_landed_says_which_block_is_the_journals_own():
    failed = {"stage": "announce", "outcome": po.BATCH_FAILED, "block_number": 40}
    landed = {"stage": "announce", "outcome": "landed", "block_number": 50}
    removed = {"stage": "withdraw", "outcome": po.BATCH_WITHDRAWN, "block_number": 70}
    unread = {"stage": "announce", "outcome": "landed", "block_number": None}
    assert po.announced_in({"announced_block": None, "history": [failed, landed, removed]}) == 50
    # An announcement that was included and failed made none, and a removal's block is not an announcement's.
    assert po.announced_in({"announced_block": None, "history": [failed, removed]}) is None
    assert po.announced_in({"announced_block": None, "history": [failed]}) is None
    assert po.announced_in({"announced_block": None, "history": [removed]}) is None
    assert po.announced_in({"announced_block": None, "history": [unread]}) is None
    # Nor is the block of any extrinsic but the announcement, whatever its outcome reads.
    for stage in (po.STAGE_WITHDRAW, po.STAGE_EXECUTE, None):
        assert po.announced_in({"announced_block": None, "history": [{**landed, "stage": stage}]}) is None
    assert po.announced_in({"announced_block": None, "history": []}) is None and po.announced_in({}) is None
    # The block the row keeps comes first; in the log, the last announcement that landed.
    assert po.announced_in({"announced_block": 44, "history": [landed]}) == 44
    assert po.announced_in({"announced_block": None, "history": [landed, {**landed, "block_number": 90}]}) == 90
    # With no block of its own, no copy is the journal's; with one, at most one copy in that block is.
    assert po.copy_kind({"history": [failed, removed]}, [40]) == po.COPY_UNDETERMINED
    assert po.copy_kind({"history": [landed]}, [50]) is None
    assert po.copy_kind({"history": [landed]}, [50, 50]) == po.COPY_DUPLICATE
    assert po.copy_kind({"history": [landed]}, [70]) == po.COPY_REPLACEMENT


def test_an_announcement_is_attached_to_its_batch_through_the_journals_log_of_its_extrinsic(payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations, batch, own, copy = _doubled(payer_journal, chain)
    _forgets(payer_journal, log=False)
    (kept,) = payer_journal.batches()
    assert kept["announced_block"] is None and po.announced_in(kept) == own
    receipt = _delay_pass(obligations, payer_journal, chain)
    # The copy in the block the log keeps is the journal's; the other is not: a duplicate, removed.
    assert receipt["foreign_copies"] == [{"batch_id": batch["batch_id"], "call_hash": batch["call_hash"],
                                          "kind": "duplicate", "announced_block": own,
                                          "standing_blocks": [own, copy], "not_made_blocks": [copy]}]
    assert f"and this journal announced it once, in block {own}: block(s) {copy} hold" in receipt["stopped"] or (
        f"in block {own}: block(s) {copy} hold" in receipt["announced"][0]["detail"])
    assert _sent(chain) == [("announce", 0), ("withdraw", 1)] and chain.announcements == []
    assert [b["state"] for b in receipt["batches"]] == [po.BATCH_SUSPENDED]


@pytest.mark.parametrize("standing", ["the journal's own", "another", "both"])
def test_a_batch_whose_announcement_cannot_be_attached_is_neither_executed_nor_removed_and_stays_reserved(
        payer_journal, standing):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations = _ledger({PAID: {"5A": 0.01}})
    _delay_pass(obligations, payer_journal, chain)
    (batch,) = payer_journal.batches()
    own = batch["announced_block"]
    if standing == "another":
        chain.announcements[0]["height"] = own + 40
    elif standing == "both":
        chain.announcements.append({"real": COLLECTOR, "call_hash": batch["call_hash"], "height": own + 40})
    blocks = sorted(a["height"] for a in chain.announcements)
    _forgets(payer_journal, log=True)
    assert po.announced_in(payer_journal.batches()[0]) is None
    chain.head = own + DAY_BLOCKS + 100             # every copy is past the delay: the oldest too
    at = chain.head
    why = (f"undetermined: its call stands announced at finalized block {at} in block(s) "
           f"{', '.join(map(str, blocks))}, and this journal does not hold the block its own announcement was "
           "finalized in. Which announcement is its own cannot be told: the age of a copy does not say")
    # A dry run says it, and marks nothing in the file.
    preview = _delay_pass(obligations, payer_journal, chain, execute=False)
    assert preview["announced"][0]["status"] == po.ANNOUNCEMENT_HELD and not payer_journal.batches()[0]["suspend"]
    for _ in range(2):
        receipt = _delay_pass(obligations, payer_journal, chain)
        # Neither executed nor removed, one copy or two, whatever their ages.
        assert _sent(chain) == [("announce", 0)] and len(chain.announcements) == len(blocks)
        assert chain.stake == 10**12 and receipt["paid"]["rao"] == 0 and receipt["batches"] == []
        (item,) = receipt["announced"]
        assert (item["status"], item["detail"]) == (po.ANNOUNCEMENT_HELD, f"it is neither executed nor removed: {why}")
        assert receipt["foreign_copies"] == [{"batch_id": batch["batch_id"], "call_hash": batch["call_hash"],
                                              "kind": "undetermined", "announced_block": None,
                                              "standing_blocks": blocks, "not_made_blocks": None}]
        # The pass says it, and stops.
        assert (f"1 announced batch(es) stand on the chain and this journal does not hold the block it announced "
                f"them in: batch {batch['batch_id']} (call {batch['call_hash']}, standing in block(s) "
                f"{', '.join(map(str, blocks))}). Which announcement is the journal's own cannot be told (the age "
                "of one does not say), so none is executed, and this pass removes none by itself. Their "
                "obligations stay reserved") in receipt["stopped"]
        assert "Every copy is removed now" not in receipt["stopped"] and receipt["planned"]["rao"] == 0
        (kept,) = payer_journal.batches()
        assert (kept["state"], kept["withdraw"], kept["suspend"]) == (po.BATCH_ANNOUNCED, None, why)
        assert set(_states(payer_journal, obligations).values()) == {ob.RESERVED}
    # A person reads the chain and has the announcement removed: every copy leaves, and the batch is suspended,
    # not released.
    payer_journal.withdraw(batch["batch_id"], reason="read on the chain: nothing executed it", by_person=True)
    removed = _delay_pass(obligations, payer_journal, chain)
    assert _sent(chain) == [("announce", 0), ("withdraw", 1)] and chain.announcements == []
    assert [b["state"] for b in removed["batches"]] == [po.BATCH_SUSPENDED]
    assert set(_states(payer_journal, obligations).values()) == {ob.RESERVED}
    # No settlement attaches the chain to it: the journal holds no block its episode begins at. Neither
    # decision is read on the chain, neither is taken on a person's word, and its obligations stay reserved.
    config = _config(payer=PAYER, payer_delay=DAY_BLOCKS)
    (kept,) = payer_journal.batches()
    unattached = (f"batch {batch['batch_id']}: this journal does not hold the block its announcement was finalized "
                  "in, so nothing on the chain can be attached to it. It is not settled, and its obligations stay "
                  "reserved")
    for settle, why in (
            (lambda: payer_journal.settle_by_hand(batch["batch_id"], landed=False, evidence="nothing executed it"),
             "the command reads both on the chain"),
            (lambda: payer_journal.settle_by_hand(batch["batch_id"], landed=True, evidence="it was executed"),
             "--landed --execution-block N"),
            (lambda: asyncio.run(po.settle_on_no_execution(payer_journal, chain, config, batch["batch_id"],
                                                           evidence="nothing executed it")), unattached),
            (lambda: asyncio.run(po.settle_on_execution(payer_journal, chain, config, batch["batch_id"],
                                                        block=chain.head, evidence="it was executed")), unattached)):
        with pytest.raises(po.PayoutError) as refused:
            settle()
        assert why in str(refused.value)
        assert payer_journal.batches() == [kept]
    assert not [c for c in chain.calls if c.startswith("block_read ")]
    after = _delay_pass(obligations, payer_journal, chain)
    assert after["stopped"] is None and _sent(chain) == [("announce", 0), ("withdraw", 1)]
    assert [b["batch_id"] for b in after["suspended_batches"]] == [batch["batch_id"]]
    assert set(_states(payer_journal, obligations).values()) == {ob.RESERVED}


def test_a_batch_that_cannot_be_attached_is_named_behind_another_stop_too(payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations = _ledger({PAID: {"5A": 0.01}})
    _delay_pass(obligations, payer_journal, chain)
    (batch,) = payer_journal.batches()
    _forgets(payer_journal, log=True)
    chain.nonce += 1            # the payer's key signed outside the journal, which no longer knows its nonce
    receipt = _delay_pass(obligations, payer_journal, chain)
    # That stop comes first, and the batch is named after it: neither hides the other.
    assert "this journal expects 1" in receipt["stopped"]
    assert (". Also: 1 announced batch(es) stand on the chain and this journal does not hold the block it "
            f"announced them in: batch {batch['batch_id']} (call {batch['call_hash']}, ") in receipt["stopped"]
    (kept,) = payer_journal.batches()
    assert kept["state"] == po.BATCH_ANNOUNCED and kept["withdraw"] is None
    assert kept["suspend"].startswith("undetermined: its call stands announced at finalized block ")
    assert _sent(chain) == [("announce", 0)] and len(chain.announcements) == 1
    assert set(_states(payer_journal, obligations).values()) == {ob.RESERVED}


def test_keeping_a_batch_reserved_is_said_of_an_announced_batch_only(payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations = _announced(payer_journal, chain)
    (batch,) = payer_journal.batches()
    payer_journal.keep_reserved(batch["batch_id"], suspend="its call stood where the journal cannot tell")
    (kept,) = payer_journal.batches()
    assert (kept["state"], kept["withdraw"], kept["suspend"]) == (
        po.BATCH_ANNOUNCED, None, "its call stood where the journal cannot tell")
    assert set(_states(payer_journal, obligations).values()) == {ob.RESERVED}
    with pytest.raises(po.PayoutError, match="is not an announced batch"):
        payer_journal.keep_reserved("no-such-batch", suspend="why")
    # A row that holds no call is not one a delayed payer announced, whatever its state says.
    with payer_journal._transaction() as db:
        db.execute("UPDATE payout_batches SET call_hash=NULL")
    with pytest.raises(po.PayoutError, match="is not an announced batch"):
        payer_journal.keep_reserved(batch["batch_id"], suspend="why")
    with payer_journal._transaction() as db:
        db.execute("UPDATE payout_batches SET call_hash=?", (batch["call_hash"],))
    _delay_pass(obligations, payer_journal, chain)          # executed: it is announced no more
    with pytest.raises(po.PayoutError, match="is not an announced batch"):
        payer_journal.keep_reserved(batch["batch_id"], suspend="why")


# -- the copies left the chain by themselves, and a person's settlement --------------------------------------------


def _paid_events(batch):
    """The events of an execution that made the batch's transfers."""
    return [{"module": "SubtensorModule", "event": "StakeTransferred",
             "attributes": [COLLECTOR, t["coldkey"], COLLECTOR_HOT, 81, 81, t["amount_rao"]]}
            for t in batch["transfers"]] + [_executed({"Ok": ()}), _SUCCESS]


def _refused_removal(journal, chain):
    """A doubled batch whose removal the pool refused: both copies stand, and the journal holds why its
    obligations are not due again. Returns (the obligations, the batch as the journal holds it)."""
    obligations, batch, own, _ = _doubled(journal, chain, later=DAY_BLOCKS + 50)
    chain.on_submit = "reject"
    _delay_pass(obligations, journal, chain)
    chain.on_submit = "include"
    (kept,) = journal.batches()
    assert kept["state"] == po.BATCH_ANNOUNCED and kept["suspend"] and len(chain.announcements) == 2
    # The younger copy leaves the chain, one block later; the journal's own is the last one.
    chain.head += 1
    for younger in sorted({a["height"] for a in chain.announcements} - {own}):
        chain.leave(younger, at=chain.head)
    return obligations, kept


@pytest.mark.parametrize("paid", [True, False])
def test_copies_that_left_the_chain_by_themselves_leave_a_batch_to_suspend_reserved_for_a_person(payer_journal, paid):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    config = _config(payer=PAYER, payer_delay=DAY_BLOCKS)
    obligations, batch = _refused_removal(payer_journal, chain)
    # Another account executes the last copy: its transfers are made, or they revert.
    theirs = chain.by_another(batch) if paid else chain.by_another(batch, events=[_executed(_REVERTED), _SUCCESS])
    sent = _sent(chain)
    receipt = _delay_pass(obligations, payer_journal, chain)
    # Without the copy this journal did not make, the pass would settle it from that execution: paid, or due
    # again. Beside one, it settles nothing: one execution read does not say that no other ran.
    (gone,) = payer_journal.batches()
    assert gone["state"] == po.BATCH_UNKNOWN and receipt["recovered"] == [] and gone["extrinsic_hash"] is None
    assert ("its proxied call succeeded" if paid else "its proxied call failed and moved no stake") in gone["detail"]
    assert f"It is not settled by this pass ({batch['suspend']})" in gone["detail"]
    assert set(_states(payer_journal, obligations).values()) == {ob.RESERVED}
    assert f"batch {batch['batch_id']}: " in receipt["stopped"] and _sent(chain) == sent
    left = gone["gone_block"]
    paid_in = next(block for block, held in chain.elsewhere.items() if any(x["extrinsic_hash"] == theirs for x in held))
    assert paid_in <= left
    # As landed, only on the execution that paid.
    with pytest.raises(po.PayoutError, match="--landed --execution-block N"):
        payer_journal.settle_by_hand(batch["batch_id"], landed=True, evidence="5Stranger executed it")
    if not paid:
        with pytest.raises(po.PayoutError, match="executed the batch's call and does not show that it paid"):
            asyncio.run(po.settle_on_execution(payer_journal, chain, config, batch["batch_id"], block=paid_in,
                                               evidence="read on the chain"))
        assert payer_journal.batches()[0]["state"] == po.BATCH_UNKNOWN
        # It paid nothing: a person says so, the chain shows it, and its transfers are due again.
        with pytest.raises(po.PayoutError, match="the command reads both on the chain"):
            payer_journal.settle_by_hand(batch["batch_id"], landed=False, evidence="the one execution reverted")
        read = asyncio.run(po.settle_on_no_execution(payer_journal, chain, config, batch["batch_id"],
                                                     evidence="the one execution reverted"))
        assert (read["first"], read["gone_block"], read["head"], read["executions"]) == (
            po.announced_in(batch), left, chain.head, [])
        assert payer_journal.batches()[0]["state"] == po.BATCH_VOID
        assert set(_states(payer_journal, obligations).values()) == {ob.DUE}
        return
    proof = asyncio.run(po.settle_on_execution(payer_journal, chain, config, batch["batch_id"], block=paid_in,
                                               evidence="read on the chain"))
    assert (proof["state"], proof["extrinsic_hash"], proof["signer"]) == (po.BATCH_FINALIZED, theirs, "5Stranger")
    (settled,) = payer_journal.batches()
    assert (settled["state"], settled["stage"], settled["extrinsic_hash"], settled["block_number"],
            settled["nonce"]) == (po.BATCH_FINALIZED, po.STAGE_EXECUTE, theirs, paid_in, None)
    assert set(_states(payer_journal, obligations).values()) == {ob.RECONCILED}
    after = _delay_pass(obligations, payer_journal, chain)
    assert after["stopped"] is None and _sent(chain) == sent and chain.stake == 10**12 - obligations[0].amount_rao


def _suspended_after_an_execution(journal, chain, *, events=None, signer="5Stranger"):
    """A doubled batch that another account executed once its own announcement was past its delay (its
    transfers were made, the younger copy stayed), and whose remaining copy a pass then removed: suspended.
    ``events``: what that execution's events were, when not the batch's transfers (given the batch).
    Returns (the obligations, the batch, the execution's block, the execution's hash)."""
    obligations, batch, own, _ = _doubled(journal, chain, later=DAY_BLOCKS + 50)
    paid_in = chain.head + 2
    theirs = chain.in_block(paid_in, batch, signer=signer, events=(events or _paid_events)(batch))
    chain.leave(own, at=paid_in)            # the execution consumed the journal's announcement, past its delay
    chain.stake -= sum(t["amount_rao"] for t in batch["transfers"])
    chain.head += 5
    receipt = _delay_pass(obligations, journal, chain)
    assert [b["state"] for b in receipt["batches"]] == [po.BATCH_SUSPENDED] and chain.announcements == []
    return obligations, journal.batch(batch["batch_id"]), paid_in, theirs


def test_a_suspended_batch_lands_only_on_the_finalized_execution_that_paid_it(payer_journal):
    from reliquary.ledger import receipts as rc
    from reliquary.ledger import verify

    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    config = _config(payer=PAYER, payer_delay=DAY_BLOCKS)
    obligations, held, paid_in, theirs = _suspended_after_an_execution(payer_journal, chain)
    own = po.announced_in(held)
    # The row holds the removal: its nonce, its hash, its block.
    assert (held["stage"], held["nonce"]) == (po.STAGE_WITHDRAW, 1) and held["extrinsic_hash"] != theirs
    removal = (held["extrinsic_hash"], held["block_number"], held["block_hash"])
    expected = payer_journal.expected_nonce()
    payer_journal.mark_receipted([held["batch_id"]])
    assert payer_journal.unreported() == []
    with pytest.raises(po.PayoutError, match="--landed --execution-block N"):
        payer_journal.settle_by_hand(held["batch_id"], landed=True, evidence="5Stranger executed it")
    proof = asyncio.run(po.settle_on_execution(payer_journal, chain, config, held["batch_id"], block=paid_in,
                                               evidence="read on the chain by the owner"))
    said = (f"extrinsic {theirs} of block {paid_in}, signed by 5Stranger, executed its announcement and its "
            "proxied call succeeded; ")
    assert proof["state"] == po.BATCH_FINALIZED and proof["detail"].startswith(said)
    assert (proof["extrinsic_hash"], proof["signer"], proof["inclusion"].block_number) == (theirs, "5Stranger", paid_in)
    (settled,) = payer_journal.batches()
    # The row holds the execution that paid, not the removal: its hash, its block, its events, and no nonce.
    assert (settled["state"], settled["stage"], settled["extrinsic_hash"], settled["block_number"],
            settled["block_hash"], settled["nonce"], settled["era_block"]) == (
        po.BATCH_FINALIZED, po.STAGE_EXECUTE, theirs, paid_in, f"0x{paid_in:064x}", None, None)
    assert [e["event"] for e in settled["events"]] == ["StakeTransferred", "ProxyExecuted", "ExtrinsicSuccess"]
    assert settled["detail"] == (f"{held['detail']}; settled by hand as landed, on the execution read on the chain: "
                                 f"{proof['detail']}: read on the chain by the owner")
    assert set(_states(payer_journal, obligations).values()) == {ob.RECONCILED}
    # The removal and its nonce are kept in the batch's history, and the journal's nonce is what it was.
    assert [(h["stage"], h["outcome"], h["nonce"], h["spent"], h["extrinsic_hash"], h["block_number"], h["block_hash"])
            for h in settled["history"]] == [
        ("announce", "landed", 0, 1, settled["history"][0]["extrinsic_hash"], own, settled["history"][0]["block_hash"]),
        ("withdraw", po.BATCH_WITHDRAWN, 1, 1, *removal)]
    assert payer_journal.expected_nonce() == expected == 2
    assert {removal[0], theirs} <= payer_journal.known_hashes()
    assert payer_journal.decisions()[-1]["decision"] == "landed"
    # A receipt lists it again, with the execution that paid: the settlement is published as any payment.
    assert [b["batch_id"] for b in payer_journal.unreported()] == [held["batch_id"]]
    after = _delay_pass(obligations, payer_journal, chain)
    (entry,) = after["unreported"]
    assert (entry["batch_id"], entry["state"], entry["stage"], entry["extrinsic_hash"], entry["block_number"],
            entry["block_hash"], entry["nonce"]) == (
        held["batch_id"], po.BATCH_FINALIZED, po.STAGE_EXECUTE, theirs, paid_in, f"0x{paid_in:064x}", None)
    assert entry["announcement"]["announced_block"] == own and entry["events"] == settled["events"]
    assert held["batch_id"] in after["reported_batch_ids"] and after["stopped"] is None
    # What is published of its announcement keeps the removal and the nonce it spent.
    assert [(e["stage"], e["outcome"], e["nonce"], e["extrinsic_hash"], e["block_number"])
            for e in entry["announcement"]["extrinsics"]] == [
        ("announce", "landed", 0, settled["history"][0]["extrinsic_hash"], own),
        ("withdraw", po.BATCH_WITHDRAWN, 1, removal[0], removal[1])]
    # And the receipt reads as any payment's: nothing wrong alone or beside its index line, and the extrinsics
    # a reader looks for in their blocks are the execution that paid and the journal's announcement.
    line = rc.index_entry(after, "payouts/receipt.json")
    assert verify.check_receipt(after, line) == [] and line["paid_batches"] == [theirs]
    assert line["rao"] == sum(t["amount_rao"] for t in held["transfers"]) > 0
    assert verify._extrinsics(after) == [
        (f"batch {held['batch_id']} payment", theirs, paid_in),
        (f"batch {held['batch_id']} announcement", settled["history"][0]["extrinsic_hash"], own)]
    assert after["suspended_batches"] == [] and _sent(chain) == [("announce", 0), ("withdraw", 1)]
    # Settled once.
    with pytest.raises(po.PayoutError, match="not waiting on a decision"):
        asyncio.run(po.settle_on_execution(payer_journal, chain, config, held["batch_id"], block=paid_in,
                                           evidence="twice"))


_WINDOW = ("block <block> is not one of blocks <own> to <gone>, from the first announcement of the batch's call to "
           "the block a pass read every copy of it gone at: an execution there is of another announcement")
_CONSUMED = (", executed the batch's call, and the chain does not show which announcement of it that consumed: it "
             "stood in block(s) {} at block {} and in block(s) {} at block {}, with a delay of 7200 blocks. The "
             "execution is not attached to the batch")
_NOT_PLAIN = ("of block <there>, signed by 5Other, holds its call and is not a plain execution of it as an "
              "announcement of payer 5Payer for the collector's coldkey ({}). What it did is not told from here: a "
              "person reads it, and the batch stays as it is")
_NOT_TOLD = ("of block <there>, signed by 5Other, executed its call, and its {} ProxyExecuted event(s) do not say "
             "whether the proxied call paid: a person reads that block, and the batch stays as it is")
_MOVE = ("block <there> holds a transfer of the collector's stake to 5ColdA, one of its destinations, {}. It may "
         "have paid the batch: a person reads that block, and the batch stays as it is")
_EPISODE_TO_HEAD = ("blocks <own> to <head>, the batch's episode (<own> to <gone>) and every block since, up to the "
                    "finalized one, ")
_TWO = ("hold 2 execution(s) of its call that paid (extrinsic {} of block {}, extrinsic {} of block {}): one, and "
        "only one, the one of block <paid_in>, proves that it landed once. The batch stays as it is, and its "
        "obligations stay reserved")


@pytest.mark.parametrize(("case", "why"), [
    ("a block that is not finalized", "is not finalized (the finalized block is"),
    ("a block before the batch's episode", _WINDOW),
    ("a block after the batch's episode", _WINDOW),
    ("an execution in the journal's own block, where no announcement left the chain",
     "signed by 5Early" + _CONSUMED.format("none", "<own-1>", "<own>", "<own>")),
    ("an execution in the block the journal's removal took the last copy off",
     "signed by 5Late" + _CONSUMED.format("<copy>", "<gone-1>", "none", "<gone>")),
    ("a journal that does not hold the delay of its announcement",
     "the journal does not hold the delay its announcement had, so the announcement an execution consumed is not "
     "told. It is not settled"),
    ("an announcement the chain does not show in the journal's block",
     "at block <own+1>, where this journal holds its announcement, the chain shows its call announced in block(s) "
     "<own>: what the journal holds and what the chain holds differ, and nothing is settled on them"),
    ("a call that stood announced before the oldest copy of the episode too",
     "its call already stood announced when this journal announced it (block(s) <own-200>), and before the oldest "
     "of those too (block(s) <own-300> at block <own-201>): where its episode begins is not told, and the batch "
     "stays as it is"),
    ("a batch announced by another payer than the one the chain is read for",
     "was announced by payer 5Before, and the chain is read here for payer 5Payer: an announcement is attached to "
     "a batch under the payer that made it. Nothing is settled"),
    ("a batch that holds no payer",
     "was announced by payer None, and the chain is read here for payer 5Payer"),
    ("copies read gone before the journal's announcement",
     "the journal holds its announcement in block <own> and read it gone at block <own-1>, before it: nothing is "
     "settled on blocks that do not follow"),
    ("a block with no execution of it", "holds 0 plain execution(s) of the batch's call"),
    ("two executions in the block", "holds 2 plain execution(s) of the batch's call"),
    ("an execution for another payer", "holds 0 plain execution(s) of the batch's call"),
    ("an execution for another account", "holds 0 plain execution(s) of the batch's call"),
    ("an execution wrapped in another call", "holds 0 plain execution(s) of the batch's call"),
    ("another call read as naming the payer and the collector", "holds 0 plain execution(s) of the batch's call"),
    ("an execution that carries more than the call", "holds 0 plain execution(s) of the batch's call"),
    ("a block below the chain's first", "block -1 is not finalized"),
    ("an extrinsic that failed", "executed the batch's call and does not show that it paid: its 1 ProxyExecuted "
                                 "event(s) do not say that the proxied call succeeded"),
    ("an execution that reverted", "executed the batch's call and does not show that it paid: its 1 ProxyExecuted "
                                   "event(s) do not say that the proxied call succeeded"),
    ("an execution that says nothing", "does not show that it paid: its 0 ProxyExecuted event(s)"),
    ("two results, the first of which says it succeeded", "does not show that it paid: its 2 ProxyExecuted "
                                                          "event(s) do not say that the proxied call succeeded"),
    ("two results that both say it succeeded", "does not show that it paid: its 2 ProxyExecuted event(s) do not "
                                               "say that the proxied call succeeded"),
    ("an extrinsic the journal already holds", "is one this journal already holds: it does not settle batch"),
    ("a block that cannot be read", "could not be fetched"),
    ("no evidence", "say what was read"),
    # What the rest of the episode holds, beside the execution named.
    ("a second execution that paid in the episode", _EPISODE_TO_HEAD + _TWO.format(
        "<theirs>", "<paid_in>", "<other>", "<there>")),
    ("an earlier execution that paid in the episode", _EPISODE_TO_HEAD + _TWO.format(
        "<other>", "<there>", "<theirs>", "<paid_in>")),
    # The episode the chain shows closed: no copy at the block a pass read them gone at, nor at the finalized one.
    ("a node behind the block its copies were read gone at",
     "the finalized block read is <gone-1>, before block <gone>, where a pass read the copies of batch <batch> gone: "
     "this node is behind, and proves nothing"),
    ("a copy that stands at the block its copies were read gone at",
     "batch <batch>: at block <gone>, where a pass read every copy of its announcement gone, the chain shows its call "
     "announced in block(s) <gone-10>: what the journal holds and what the chain holds differ, and nothing is "
     "settled on them"),
    ("its call stands announced again at the finalized block",
     "batch <batch>: its call stands announced again at finalized block <head> (block(s) <head>). While it stands, "
     "any account may execute it once it is past its delay: the collector's coldkey rejects it "
     "(Proxy.reject_announcement), and the batch is settled once it is gone"),
    # Every block since the episode, up to the finalized one, is read too.
    ("after the episode, a second execution that paid", _EPISODE_TO_HEAD + _TWO.format(
        "<theirs>", "<paid_in>", "<other>", "<there>")),
    ("after the episode, a transfer to one of its destinations made by hand",
     _MOVE.format("made by extrinsic <other>, which is neither an execution of its call that paid nor the payment "
                  "of another batch of this journal")),
    ("elsewhere in the episode, an execution for another payer", _NOT_PLAIN.format("Proxy.proxy_announced")),
    ("elsewhere in the episode, an execution for another account", _NOT_PLAIN.format("Proxy.proxy_announced")),
    ("elsewhere in the episode, its call wrapped in another call", _NOT_PLAIN.format("Utility.batch")),
    ("elsewhere in the episode, its call sent as it is", _NOT_PLAIN.format("SubtensorModule.transfer_stake")),
    ("elsewhere in the episode, an execution that carries more than the call",
     _NOT_PLAIN.format("Proxy.proxy_announced")),
    ("elsewhere in the episode, another call read as naming the payer and the collector",
     _NOT_PLAIN.format("Utility.batch")),
    ("elsewhere in the episode, an execution that says nothing", _NOT_TOLD.format(0)),
    ("elsewhere in the episode, an execution whose events are neither a success nor a failure", _NOT_TOLD.format(0)),
    ("elsewhere in the episode, an execution that failed after its proxied call succeeded", _NOT_TOLD.format(1)),
    ("elsewhere in the episode, an execution with two results", _NOT_TOLD.format(2)),
    ("elsewhere in the episode, an execution with two results, the first a failure", _NOT_TOLD.format(2)),
    ("elsewhere in the episode, an execution that failed and moved stake", _NOT_TOLD.format(0)),
    ("elsewhere in the episode, an execution that reverted and moved stake", _NOT_TOLD.format(1)),
    ("elsewhere in the episode, a transfer to one of its destinations made by hand",
     _MOVE.format("made by extrinsic <other>, which is neither an execution of its call that paid nor the payment "
                  "of another batch of this journal")),
    ("elsewhere in the episode, a transfer to one of its destinations that belongs to no extrinsic",
     _MOVE.format("that belongs to no extrinsic")),
    ("elsewhere in the episode, a transfer event that cannot be read",
     "a StakeTransferred event of block <there> could not be read (['5Collector']): whether it paid the batch is "
     "not told, and the batch stays as it is"),
    ("a block of the episode that cannot be read", "block <there> could not be fetched"),
    ("an episode longer than the most blocks read",
     "<blocks> blocks are to be read (blocks <own> to <head>) to tell which executions of its call paid, more than "
     "<blocks-1>. Run the command again with --scan-blocks <blocks>: each block is fetched whole, which takes time"),
    ("a most blocks to read that is no number", "the most blocks to read is a whole number >= 0, got True"),
])
def test_a_block_that_does_not_prove_the_execution_settles_nothing(payer_journal, case, why):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    config = _config(payer=PAYER, payer_delay=DAY_BLOCKS)
    obligations, held, paid_in, theirs = _suspended_after_an_execution(payer_journal, chain)
    own, gone, copy = po.announced_in(held), held["gone_block"], po.announced_in(held) + DAY_BLOCKS + 50
    block, evidence, there, other, most = paid_in, "read on the chain", paid_in + 3, None, po.SCAN_BLOCKS
    paid, amount = _paid_events(held), held["transfers"][0]["amount_rao"]
    moved = {"module": "SubtensorModule", "event": "StakeTransferred",
             "attributes": [COLLECTOR, "5ColdA", COLLECTOR_HOT, 81, 81, amount]}

    def tamper(sql, *args):
        with payer_journal._transaction() as db:
            db.execute(sql, args)

    if case == "a block that is not finalized":
        block = chain.head + 1
        chain.in_block(block, held, events=paid)
    elif case == "a block before the batch's episode":
        block = own - 1
        chain.in_block(block, held, events=paid)
    elif case == "a block after the batch's episode":
        chain.head += 3
        block = gone + 1
        chain.in_block(block, held, events=paid)
    elif case == "an execution in the journal's own block, where no announcement left the chain":
        block = own
        chain.in_block(block, held, signer="5Early", events=paid)
    elif case == "an execution in the block the journal's removal took the last copy off":
        block = gone
        chain.in_block(block, held, signer="5Late", events=paid)
    elif case == "a journal that does not hold the delay of its announcement":
        tamper("UPDATE payout_batches SET delay=NULL")
    elif case == "an announcement the chain does not show in the journal's block":
        tamper("UPDATE payout_batches SET announced_block=?", own + 1)
    elif case == "a call that stood announced before the oldest copy of the episode too":
        # Two announcements of the call older than the journal's: one still stood when the journal made its
        # own, the other had left by then.
        for height, left in ((own - 200, gone), (own - 300, own - 100)):
            chain.left.append(({"real": COLLECTOR, "call_hash": held["call_hash"], "height": height}, left))
    elif case == "a batch announced by another payer than the one the chain is read for":
        tamper("UPDATE payout_batches SET payer=?", "5Before")
    elif case == "a batch that holds no payer":
        tamper("UPDATE payout_batches SET payer=NULL")
    elif case == "copies read gone before the journal's announcement":
        tamper("UPDATE payout_batches SET gone_block=?", own - 1)
    elif case == "a block with no execution of it":
        block = paid_in + 1
    elif case == "two executions in the block":
        chain.in_block(paid_in, held, signer="5Other", events=paid)
    elif case in ("an execution for another payer", "an execution for another account",
                  "an execution wrapped in another call"):
        block = paid_in + 1
        names = {"an execution for another payer": {"delegate": "5AnotherPayer"},
                 "an execution for another account": {"real": "5AnotherCollector"},
                 "an execution wrapped in another call": {"call": "Utility.batch", "carries": "call"}}[case]
        chain.in_block(block, held, events=paid, **names)
    elif case == "another call read as naming the payer and the collector":
        # The outermost call's name alone refuses it, were a reader to name both accounts for another call.
        block = paid_in + 1
        chain.in_block(block, held, events=paid, call="Utility.batch", carries="call")
        chain.elsewhere[block][-1].update(delegate=PAYER, real=COLLECTOR)
    elif case == "an execution that carries more than the call":
        block = paid_in + 1
        chain.in_block(block, held, events=paid, tail=b"\x01")
    elif case == "a block below the chain's first":
        block = -1
        chain.in_block(block, held, events=paid)
    elif case == "an extrinsic that failed":
        block = paid_in + 1
        chain.in_block(block, held, events=[_executed({"Ok": ()}), _FAILED])
    elif case == "an execution that reverted":
        block = paid_in + 1
        chain.in_block(block, held, events=[_executed(_REVERTED), _SUCCESS])
    elif case == "an execution that says nothing":
        block = paid_in + 1
        chain.in_block(block, held, events=[_SUCCESS])
    elif case == "two results, the first of which says it succeeded":
        # The batch's transfers, a result that says the proxied call succeeded, then one that says it did not:
        # one extrinsic with two results does not say which of them is the batch's.
        block = paid_in + 1
        chain.in_block(block, held, events=[*paid[:-1], _executed(_REVERTED), _SUCCESS])
    elif case == "two results that both say it succeeded":
        block = paid_in + 1
        chain.in_block(block, held, events=[*paid[:-1], _executed({"Ok": ()}), _SUCCESS])
    elif case == "an extrinsic the journal already holds":
        tamper("UPDATE payout_extrinsics SET extrinsic_hash=? WHERE stage='announce'", theirs)
    elif case == "a block that cannot be read":
        chain.unreadable_blocks = True
    elif case == "no evidence":
        evidence = " "
    elif case == "a second execution that paid in the episode":
        other = chain.in_block(there, held, signer="5Other", events=paid)
    elif case == "an earlier execution that paid in the episode":
        there = paid_in - 3
        other = chain.in_block(there, held, signer="5Other", events=paid)
    elif case == "a node behind the block its copies were read gone at":
        chain.head = gone - 1
        assert block <= chain.head
    elif case == "a copy that stands at the block its copies were read gone at":
        # Announced after the execution, it stands at that block and leaves the chain in the next one.
        chain.left.append(({"real": COLLECTOR, "call_hash": held["call_hash"], "height": gone - 10}, gone + 1))
        chain.head += 3
    elif case == "its call stands announced again at the finalized block":
        chain.head += 3
        chain.announcements.append({"real": COLLECTOR, "call_hash": held["call_hash"], "height": chain.head})
    elif case == "after the episode, a second execution that paid":
        chain.head += 6
        there = gone + 2
        other = chain.in_block(there, held, signer="5Other", events=paid)
    elif case == "after the episode, a transfer to one of its destinations made by hand":
        chain.head += 6
        there = gone + 2
        other = chain.transfer_in(there, "5ColdA", amount)
    elif case == "elsewhere in the episode, another call read as naming the payer and the collector":
        chain.in_block(there, held, signer="5Other", events=paid, call="Utility.batch", carries="call")
        chain.elsewhere[there][-1].update(delegate=PAYER, real=COLLECTOR)
    elif case.startswith("elsewhere in the episode, an execution") or case.startswith("elsewhere in the episode, its"):
        names = {
            "an execution for another payer": {"delegate": "5AnotherPayer", "events": paid},
            "an execution for another account": {"real": "5AnotherCollector", "events": paid},
            "its call wrapped in another call": {"call": "Utility.batch", "carries": "call", "events": paid},
            "its call sent as it is": {"call": "SubtensorModule.transfer_stake", "carries": "call", "events": paid},
            "an execution that carries more than the call": {"tail": b"\x01", "events": paid},
            "an execution that says nothing": {"events": [_SUCCESS]},
            "an execution whose events are neither a success nor a failure": {
                "events": [{"module": "System", "event": "Remarked", "attributes": {}}]},
            "an execution that failed after its proxied call succeeded": {"events": [_executed({"Ok": ()}), _FAILED]},
            "an execution with two results": {"events": [_executed({"Ok": ()}), _executed(_REVERTED), _SUCCESS]},
            "an execution with two results, the first a failure": {
                "events": [_executed(_REVERTED), _executed({"Ok": ()}), _SUCCESS]},
            "an execution that failed and moved stake": {"events": [moved, _FAILED]},
            "an execution that reverted and moved stake": {"events": [moved, _executed(_REVERTED), _SUCCESS]},
        }[case.removeprefix("elsewhere in the episode, ")]
        chain.in_block(there, held, signer="5Other", **names)
    elif case == "elsewhere in the episode, a transfer to one of its destinations made by hand":
        other = chain.transfer_in(there, "5ColdA", amount)
    elif case == "elsewhere in the episode, a transfer to one of its destinations that belongs to no extrinsic":
        chain.blockwide[there] = [moved]
    elif case == "elsewhere in the episode, a transfer event that cannot be read":
        chain.blockwide[there] = [{**moved, "attributes": [COLLECTOR]}]
    elif case == "a block of the episode that cannot be read":
        there = own + 5
        chain.unread.add(there)
    elif case == "an episode longer than the most blocks read":
        chain.head += 4
        most = chain.head - own
    else:
        assert case == "a most blocks to read that is no number"
        most = True
    held, head = payer_journal.batch(held["batch_id"]), chain.head
    with pytest.raises(po.PayoutError) as refused:
        asyncio.run(po.settle_on_execution(payer_journal, chain, config, held["batch_id"], block=block,
                                           evidence=evidence, max_blocks=most))
    for name, value in (("<block>", block), ("<own>", own), ("<own-1>", own - 1), ("<own+1>", own + 1),
                        ("<own-200>", own - 200), ("<own-201>", own - 201), ("<own-300>", own - 300),
                        ("<gone>", gone), ("<gone-1>", gone - 1), ("<gone-10>", gone - 10), ("<copy>", copy),
                        ("<paid_in>", paid_in), ("<there>", there), ("<theirs>", theirs), ("<other>", other),
                        ("<batch>", held["batch_id"]), ("<head>", head), ("<blocks>", head - own + 1),
                        ("<blocks-1>", head - own)):
        why = why.replace(name, str(value))
    assert "<" not in why and why in str(refused.value)
    # Nothing is settled: the batch is suspended as it was, its removal in its row, its obligations reserved.
    (kept,) = payer_journal.batches()
    assert {k: v for k, v in kept.items() if k != "history"} == {k: v for k, v in held.items() if k != "history"}
    assert kept["state"] == po.BATCH_SUSPENDED
    assert set(_states(payer_journal, obligations).values()) == {ob.RESERVED}


def test_the_block_that_closes_the_episode_itself_proves_an_execution(payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    config = _config(payer=PAYER, payer_delay=DAY_BLOCKS)
    obligations, batch = _refused_removal(payer_journal, chain)
    own = po.announced_in(batch)
    theirs = chain.by_another(batch, signer="5Late")
    chain.head -= 4                 # the pass reads the chain at the very block of that execution
    paid_in = chain.head
    assert [x["extrinsic_hash"] for x in chain.elsewhere[paid_in]] == [theirs]
    _delay_pass(obligations, payer_journal, chain)
    (gone,) = payer_journal.batches()
    assert (gone["state"], gone["gone_block"]) == (po.BATCH_UNKNOWN, paid_in) and chain.head == paid_in
    # The last block of the episode, which is the finalized one too: an execution there proves it.
    proof = asyncio.run(po.settle_on_execution(payer_journal, chain, config, batch["batch_id"], block=paid_in,
                                               evidence="read at the finalized block"))
    assert (proof["state"], proof["extrinsic_hash"], proof["inclusion"].block_number, proof["signer"]) == (
        po.BATCH_FINALIZED, theirs, paid_in, "5Late")
    # What attached it: the journal's own announcement left the chain in that block, past its delay, and the
    # execution is the only one of the call that paid from the journal's announcement to that block.
    assert proof["consumed"] == [own]
    assert proof["episode"] == {"first": own, "gone": paid_in, "older": [], "head": paid_in,
                                "blocks": paid_in - own + 1}
    assert proof["detail"].endswith(
        f"; it consumed the announcement of block(s) {own}, and is the one execution of the call that paid in the "
        f"{paid_in - own + 1} block(s) read, {own} to {paid_in}: the batch's episode ({own} to {paid_in}) and every "
        "block since, up to the finalized one")
    assert [int(c.split()[1]) for c in chain.calls if c.startswith("block_read ")] == list(range(own, paid_in + 1))
    assert payer_journal.batches()[0]["block_number"] == paid_in
    assert set(_states(payer_journal, obligations).values()) == {ob.RECONCILED}


def test_an_execution_read_as_paying_otherwise_settles_the_batch_as_paid_not_as_planned(payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    config = _config(payer=PAYER, payer_delay=DAY_BLOCKS)

    def elsewhere(batch):
        # One plain execution of the batch's call that succeeded, whose events name another coldkey.
        events = _paid_events(batch)
        events[0] = {**events[0], "attributes": [COLLECTOR, "5Elsewhere", COLLECTOR_HOT, 81, 81,
                                                   batch["transfers"][0]["amount_rao"]]}
        return events

    obligations, held, paid_in, theirs = _suspended_after_an_execution(payer_journal, chain, events=elsewhere,
                                                                       signer="5Odd")
    proof = asyncio.run(po.settle_on_execution(payer_journal, chain, config, held["batch_id"], block=paid_in,
                                               evidence="read on the chain"))
    assert proof["state"] == po.BATCH_MISMATCH and proof["extrinsic_hash"] == theirs
    assert proof["detail"].endswith("landed, not as planned; a person must check where the stake went")
    (settled,) = payer_journal.batches()
    assert (settled["state"], settled["stage"], settled["extrinsic_hash"], settled["nonce"]) == (
        po.BATCH_MISMATCH, po.STAGE_EXECUTE, theirs, None)
    # Paid: never announced again, and a pass stops on it until a person has checked where the stake went.
    assert set(_states(payer_journal, obligations).values()) == {ob.FINALIZED}
    assert f"{held['batch_id']} (mismatch) wait on a person" in _delay_pass(obligations, payer_journal, chain)["stopped"]
    payer_journal.settle_by_hand(held["batch_id"], landed=True, evidence="the stake went to 5Elsewhere: read")
    assert payer_journal.batches()[0]["state"] == po.BATCH_FINALIZED
    assert _delay_pass(obligations, payer_journal, chain)["stopped"] is None


def _older_copy(journal, chain, *, events=None, age=DAY_BLOCKS + 10):
    """A batch whose call already stood announced, ``age`` blocks before the journal announced it. In the
    very block of the journal's announcement another account executes that older copy (``events``: what that
    did, by default the batch's transfers). The call is then announced once more outside the journal, and a
    pass removes every copy: suspended. Returns (the obligations, the batch, the older copy's block, the
    execution's hash)."""
    obligations = _ledger({PAID: {"5A": 0.01}})
    _delay_pass(obligations, journal, chain)
    (batch,) = journal.batches()
    own = batch["announced_block"]
    older = own - age
    theirs = chain.in_block(own, batch, signer="5Early", events=events or _paid_events(batch))
    chain.left.append(({"real": COLLECTOR, "call_hash": batch["call_hash"], "height": older}, own))
    chain.head += 20
    chain.announcements.append({"real": COLLECTOR, "call_hash": batch["call_hash"], "height": chain.head})
    receipt = _delay_pass(obligations, journal, chain)
    assert [b["state"] for b in receipt["batches"]] == [po.BATCH_SUSPENDED] and chain.announcements == []
    return obligations, journal.batch(batch["batch_id"]), older, theirs


def _block_reads(chain):
    return [int(c.split()[1]) for c in chain.calls if c.startswith("block_read ")]


def test_an_older_copy_begins_the_episode_and_may_be_executed_in_the_journals_own_block(payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    config = _config(payer=PAYER, payer_delay=DAY_BLOCKS)
    obligations, held, older, theirs = _older_copy(payer_journal, chain)
    own, gone = po.announced_in(held), held["gone_block"]
    chain.head += 7                 # read some blocks past the one its copies were read gone at
    head = chain.head
    assert asyncio.run(po.episode_blocks(held, chain, config)) == (older, gone, [older])
    # A block before the older copy is not of the episode; the journal's own block is.
    with pytest.raises(po.PayoutError, match=f"block {older - 1} is not one of blocks {older} to {gone}, from the "
                                             "first announcement of the batch's call"):
        asyncio.run(po.settle_on_execution(payer_journal, chain, config, held["batch_id"], block=older - 1,
                                           evidence="read on the chain"))
    assert _block_reads(chain) == []
    proof = asyncio.run(po.settle_on_execution(payer_journal, chain, config, held["batch_id"], block=own,
                                               evidence="read on the chain"))
    assert (proof["state"], proof["extrinsic_hash"], proof["signer"]) == (po.BATCH_FINALIZED, theirs, "5Early")
    # It consumed the older copy, past its delay, and every block from that copy's to the finalized one is
    # read, none skipped.
    assert proof["consumed"] == [older]
    assert proof["episode"] == {"first": older, "gone": gone, "older": [older], "head": head,
                                "blocks": head - older + 1}
    assert _block_reads(chain) == list(range(older, head + 1))
    assert proof["detail"].endswith(
        f"; it consumed the announcement of block(s) {older}, and is the one execution of the call that paid in "
        f"the {head - older + 1} block(s) read, {older} to {head}: the batch's episode ({older} to {gone}) and "
        "every block since, up to the finalized one")
    (settled,) = payer_journal.batches()
    assert settled["block_number"] == own
    assert set(_states(payer_journal, obligations).values()) == {ob.RECONCILED}
    # The receipt keeps the journal's announcement where it landed, and publishes apart the block of the copy
    # that execution consumed: the older one.
    assert (settled["announced_block"], settled["consumed_blocks"]) == (own, [older])
    entry = po._row_receipt(settled)
    assert (entry["announcement"]["announced_block"], entry["announcement"]["consumed_blocks"]) == (own, [older])


@pytest.mark.parametrize("age", [DAY_BLOCKS, DAY_BLOCKS - 1])
def test_the_announcement_an_execution_consumed_is_one_past_its_delay_to_the_block(payer_journal, age):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    config = _config(payer=PAYER, payer_delay=DAY_BLOCKS)
    obligations, held, older, theirs = _older_copy(payer_journal, chain, age=age)
    own = po.announced_in(held)
    settle = functools.partial(po.settle_on_execution, payer_journal, chain, config, held["batch_id"], block=own,
                               evidence="read on the chain")
    if age == DAY_BLOCKS:
        # Exactly the delay old: executable in that block, as the pallet has it.
        assert asyncio.run(settle())["consumed"] == [older]
        assert payer_journal.batches()[0]["state"] == po.BATCH_FINALIZED
        return
    with pytest.raises(po.PayoutError) as refused:
        asyncio.run(settle())
    assert ("signed by 5Early" + _CONSUMED.format(older, own - 1, own, own)) in str(refused.value)
    assert payer_journal.batches()[0]["state"] == po.BATCH_SUSPENDED


def test_a_batch_settled_as_paying_nothing_is_read_from_the_older_copy_too(payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    config = _config(payer=PAYER, payer_delay=DAY_BLOCKS)
    # The older copy was executed, and its transfers reverted: nothing moved.
    obligations, held, older, _ = _older_copy(payer_journal, chain, events=[_executed(_REVERTED), _SUCCESS])
    own, gone = po.announced_in(held), held["gone_block"]
    chain.head += 9
    read = asyncio.run(po.settle_on_no_execution(payer_journal, chain, config, held["batch_id"],
                                                 evidence="the one execution reverted"))
    assert (read["first"], read["older"], read["blocks"], read["head"]) == (
        older, [older], chain.head - older + 1, chain.head)
    assert read["detail"] == (
        f"at finalized block {chain.head} no announcement of its call stands, and no execution of it paid in the "
        f"{chain.head - older + 1} block(s) read, {older} to {chain.head}: from the first announcement of its call "
        f"(an older copy, announced in block(s) {older}; this journal's in block {own}), past block {gone}, where "
        "every copy was read gone")
    assert _block_reads(chain) == list(range(older, chain.head + 1))
    assert payer_journal.batches()[0]["state"] == po.BATCH_VOID
    assert set(_states(payer_journal, obligations).values()) == {ob.DUE}


def test_what_moved_nothing_or_is_not_the_batchs_does_not_hinder_the_proof(payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    config = _config(payer=PAYER, payer_delay=DAY_BLOCKS)
    obligations, held, paid_in, theirs = _suspended_after_an_execution(payer_journal, chain)
    amount = held["transfers"][0]["amount_rao"]
    # In the episode beside the execution that paid: two more executions of the call, by anyone, that moved
    # nothing (one refused outright, one whose transfers reverted); a transfer to the batch's destination from
    # another coldkey; and a transfer of the collector's stake to a coldkey the batch does not pay.
    chain.in_block(paid_in + 2, held, signer="5Other", events=[_FAILED])
    chain.in_block(paid_in + 3, held, signer="5Third", events=[_executed(_REVERTED), _SUCCESS])
    chain.transfer_in(paid_in + 4, "5ColdA", amount, signer="5Friend", origin="5Friend")
    chain.transfer_in(paid_in + 4, "5ColdB", amount)
    chain.blockwide[paid_in + 5] = [{"module": "SubtensorModule", "event": "StakeTransferred",
                                     "attributes": ["5Friend", "5ColdA", COLLECTOR_HOT, 81, 81, amount]},
                                    {"module": "Balances", "event": "Deposit", "attributes": [COLLECTOR, 7]}]
    proof = asyncio.run(po.settle_on_execution(payer_journal, chain, config, held["batch_id"], block=paid_in,
                                               evidence="read on the chain"))
    assert (proof["state"], proof["extrinsic_hash"]) == (po.BATCH_FINALIZED, theirs)
    assert set(_states(payer_journal, obligations).values()) == {ob.RECONCILED}


_LATER = PAID + "-later"                # a second order of the collector's
_TWO_ORDERS = (PAID, _LATER)


def _two_batches_to_one_coldkey(journal, chain):
    """Yesterday's batch and today's, to the same coldkey. The journal executes yesterday's while today's
    waits; today's is then announced again outside the journal, executed by another account once past its
    delay, and its last copy removed by a pass: suspended. Returns (the obligations, yesterday's batch,
    today's, the block today's was paid in, that execution's hash)."""
    both = _ledger({PAID: {"5A": 0.01}, _LATER: {"5A": 0.03}})
    _delay_pass([o for o in both if o.task_id == PAID], journal, chain, collector=_TWO_ORDERS)
    chain.head += 100
    _delay_pass(both, journal, chain, collector=_TWO_ORDERS)
    first, second = sorted(journal.batches(), key=lambda b: b["announced_block"])
    own = second["announced_block"]
    chain.head = first["announced_block"] + DAY_BLOCKS       # yesterday's is past its delay, today's is not
    _delay_pass(both, journal, chain, collector=_TWO_ORDERS)
    first = journal.batch(first["batch_id"])
    assert first["state"] == po.BATCH_FINALIZED and own < first["block_number"]
    chain.head = own + DAY_BLOCKS + 50
    chain.announcements.append({"real": COLLECTOR, "call_hash": second["call_hash"], "height": chain.head})
    paid_in = chain.head + 2
    theirs = chain.in_block(paid_in, second, events=_paid_events(second))
    chain.leave(own, at=paid_in)
    chain.stake -= sum(t["amount_rao"] for t in second["transfers"])
    chain.head += 5
    receipt = _delay_pass(both, journal, chain, collector=_TWO_ORDERS)
    assert [b["state"] for b in receipt["batches"]] == [po.BATCH_SUSPENDED]
    return both, first, journal.batch(second["batch_id"]), paid_in, theirs


@pytest.mark.parametrize("other", ["paid", "not settled as paid", "paid, not as planned", "of the same obligations",
                                   "a removal", "paid, held in another block", "paid, its transfers not the ones made"])
def test_what_the_journal_paid_for_another_batch_in_the_episode_is_that_batchs_own(payer_journal, other):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    config = _config(payer=PAYER, payer_delay=DAY_BLOCKS)
    obligations, first, held, paid_in, theirs = _two_batches_to_one_coldkey(payer_journal, chain)
    assert [t["coldkey"] for t in first["transfers"]] == [t["coldkey"] for t in held["transfers"]] == ["5ColdA"]
    assert po.announced_in(held) < first["block_number"] < held["gone_block"]
    paid_at = first["block_number"]
    with payer_journal._transaction() as db:
        if other == "not settled as paid":
            db.execute("UPDATE payout_batches SET state=? WHERE batch_id=?", (po.BATCH_UNKNOWN, first["batch_id"]))
        elif other == "paid, not as planned":
            db.execute("UPDATE payout_batches SET state=? WHERE batch_id=?", (po.BATCH_MISMATCH, first["batch_id"]))
        elif other == "paid, held in another block":
            db.execute("UPDATE payout_batches SET block_number=? WHERE batch_id=?", (paid_at + 1, first["batch_id"]))
        elif other == "paid, its transfers not the ones made":
            db.execute("UPDATE payout_batches SET transfers=? WHERE batch_id=?",
                       (json.dumps([{**first["transfers"][0], "coldkey": "5ColdZ"}]), first["batch_id"]))
        elif other == "of the same obligations":
            shared = [{**first["transfers"][0], "obligation_ids": [*first["transfers"][0]["obligation_ids"],
                                                                   *held["transfers"][0]["obligation_ids"]]}]
            db.execute("UPDATE payout_batches SET transfers=? WHERE batch_id=?",
                       (json.dumps(shared), first["batch_id"]))
        elif other == "a removal":
            db.execute("UPDATE payout_batches SET stage=? WHERE batch_id=?", (po.STAGE_WITHDRAW, first["batch_id"]))
    first = payer_journal.batch(first["batch_id"])
    # Only a batch paid as planned (not one a person must check), of other obligations, and whose row holds its
    # payment, with what the journal holds of that payment: its block and its transfers.
    listed = other in ("paid", "paid, held in another block", "paid, its transfers not the ones made")
    theirs_too = {first["extrinsic_hash"]: {"batch_id": first["batch_id"], "block_number": first["block_number"],
                                            "transfers": first["transfers"]}} if listed else {}
    assert payer_journal.paid_elsewhere(held["batch_id"]) == theirs_too
    # Nor is a batch its own other, or one that holds no extrinsic.
    assert payer_journal.paid_elsewhere(first["batch_id"]) == {}
    settle = functools.partial(po.settle_on_execution, payer_journal, chain, config, held["batch_id"],
                               block=paid_in, evidence="read on the chain")
    if other != "paid":
        # The transfer the journal made to that coldkey in the episode is then no batch's, or not as the journal
        # holds that batch's payment: it may be this one's.
        with pytest.raises(po.PayoutError) as refused:
            asyncio.run(settle())
        why = {"paid, held in another block":
               f"the payment this journal holds for batch {first['batch_id']}, and the journal holds that payment in "
               f"block {paid_at + 1}, not in this one",
               "paid, its transfers not the ones made":
               f"the payment this journal holds for batch {first['batch_id']}, and its events in this block are not "
               "that batch's transfers (StakeTransferred destinations {'5ColdA': 1} differ from the batch's "
               "{'5ColdZ': 1})"}.get(other, "which is neither an execution of its call that paid nor the payment of "
                                            "another batch of this journal")
        assert str(refused.value) == (
            f"batch {held['batch_id']}: block {paid_at} holds a transfer of the collector's stake to 5ColdA, one of "
            f"its destinations, made by extrinsic {first['extrinsic_hash']}, {why}. It may have paid the batch: a "
            "person reads that block, and the batch stays as it is")
        assert payer_journal.batch(held["batch_id"])["state"] == po.BATCH_SUSPENDED
        assert set(_states(payer_journal, [o for o in obligations if o.task_id == _LATER]).values()) == {ob.RESERVED}
        return
    proof = asyncio.run(settle())
    assert (proof["state"], proof["extrinsic_hash"]) == (po.BATCH_FINALIZED, theirs)
    assert payer_journal.batch(held["batch_id"])["state"] == po.BATCH_FINALIZED


def _same_call_paid_later(journal, chain):
    """A suspended batch that paid nothing, then another batch of the journal with the same transfers (the same
    coldkey, the same amount: the same call), announced after the first one's copies were read gone and
    executed by the journal. Returns (the obligations, the suspended batch, the later one)."""
    both = _ledger({PAID: {"5A": 0.01}, _LATER: {"5A": 0.01}})
    earlier = [o for o in both if o.task_id == PAID]
    _delay_pass(earlier, journal, chain, collector=_TWO_ORDERS)
    (batch,) = journal.batches()
    chain.head += 50
    chain.announcements.append({"real": COLLECTOR, "call_hash": batch["call_hash"], "height": chain.head})
    _delay_pass(earlier, journal, chain, collector=_TWO_ORDERS)
    held = journal.batch(batch["batch_id"])
    assert held["state"] == po.BATCH_SUSPENDED
    _delay_pass(both, journal, chain, collector=_TWO_ORDERS)
    chain.head += DAY_BLOCKS
    _delay_pass(both, journal, chain, collector=_TWO_ORDERS)
    (later,) = [b for b in journal.batches() if b["batch_id"] != held["batch_id"]]
    assert (later["state"], later["call"], later["stage"]) == (po.BATCH_FINALIZED, held["call"], po.STAGE_EXECUTE)
    assert held["gone_block"] < later["announced_block"] < later["block_number"] <= chain.head
    return both, held, later


@pytest.mark.parametrize("other", ["of other obligations", "of the same obligations", "not settled as paid"])
def test_a_later_payment_of_the_same_call_is_left_out_only_when_it_is_another_batchs(payer_journal, other):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    config = _config(payer=PAYER, payer_delay=DAY_BLOCKS)
    obligations, held, later = _same_call_paid_later(payer_journal, chain)
    with payer_journal._transaction() as db:
        if other == "of the same obligations":
            db.execute("UPDATE payout_batches SET transfers=? WHERE batch_id=?",
                       (json.dumps(held["transfers"]), later["batch_id"]))
        elif other == "not settled as paid":
            db.execute("UPDATE payout_batches SET state=? WHERE batch_id=?", (po.BATCH_UNKNOWN, later["batch_id"]))
    settle = functools.partial(po.settle_on_no_execution, payer_journal, chain, config, held["batch_id"],
                               evidence="both copies read gone")
    if other == "of other obligations":
        read = asyncio.run(settle())
        assert read["executions"] == [] and read["head"] == chain.head >= later["block_number"]
        assert payer_journal.batch(held["batch_id"])["state"] == po.BATCH_VOID
        return
    with pytest.raises(po.PayoutError) as refused:
        asyncio.run(settle())
    assert str(refused.value) == (
        f"batch {held['batch_id']}: extrinsic {later['extrinsic_hash']} of block {later['block_number']}, signed "
        f"by {PAYER}, executed its call and its proxied call succeeded, after block {held['gone_block']}, where a "
        "pass read every copy of its announcement gone: that payment is attached to no batch of this journal, and "
        "may be this one's transfers made once. The batch stays as it is: a person reads that block")
    assert payer_journal.batch(held["batch_id"])["state"] == po.BATCH_SUSPENDED
    # Nor does the later batch's own block prove that this one landed: it is past its episode.
    with pytest.raises(po.PayoutError, match=f"block {later['block_number']} is not one of blocks"):
        asyncio.run(po.settle_on_execution(payer_journal, chain, config, held["batch_id"],
                                           block=later["block_number"], evidence="read on the chain"))


@pytest.mark.parametrize(("case", "why"), [
    ("its call stands announced again",
     "batch <batch>: its call stands announced again at finalized block <head> (block(s) <head>). While it stands, "
     "any account may execute it once it is past its delay: the collector's coldkey rejects it "
     "(Proxy.reject_announcement), and the batch is settled once it is gone"),
    ("a node behind the block its copies were read gone at",
     "the finalized block read is <gone-1>, before block <gone>, where a pass read the copies of batch <batch> "
     "gone: this node is behind, and proves nothing"),
    ("an execution that paid after its copies were read gone",
     "signed by 5Other, executed its call and its proxied call succeeded, after block <gone>, where a pass read "
     "every copy of its announcement gone: that payment is attached to no batch of this journal, and may be this "
     "one's transfers made once. The batch stays as it is: a person reads that block"),
    ("since its copies were read gone, an execution for another payer", _NOT_PLAIN.format("Proxy.proxy_announced")),
    ("since its copies were read gone, an execution that says nothing", _NOT_TOLD.format(0)),
    ("since its copies were read gone, a transfer to one of its destinations made by hand",
     _MOVE.format("made by extrinsic <other>, which is neither an execution of its call that paid nor the payment "
                  "of another batch of this journal")),
    ("since its copies were read gone, a block that cannot be read", "block <there> could not be fetched"),
    ("more blocks to the finalized one than the most read",
     "<blocks> blocks are to be read (blocks <own> to <head>) to tell which executions of its call paid, more than "
     "<blocks-1>. Run the command again with --scan-blocks <blocks>: each block is fetched whole, which takes time"),
    ("a journal that does not hold the block the copies were read gone at",
     "no pass has read every copy of its announcement gone from the chain, so the blocks an execution of it can "
     "be in have no end"),
    ("a batch announced by another payer than the one the chain is read for",
     "batch <batch> was announced by payer 5Before, and the chain is read here for payer 5Payer: an announcement "
     "is attached to a batch under the payer that made it. Nothing is settled"),
    ("no evidence", "say what was read"),
    ("a batch that is not waiting", "batch no-such-batch is not waiting on a decision"),
])
def test_a_chain_that_does_not_show_that_nothing_paid_settles_nothing(payer_journal, case, why):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    config = _config(payer=PAYER, payer_delay=DAY_BLOCKS)
    obligations, batch, own, _ = _doubled(payer_journal, chain)
    _delay_pass(obligations, payer_journal, chain)
    held = payer_journal.batch(batch["batch_id"])
    gone, name, evidence, most, other = held["gone_block"], held["batch_id"], "both copies read gone", po.SCAN_BLOCKS, None
    chain.head += 12
    there = gone + 6
    paid = _paid_events(held)
    if case == "its call stands announced again":
        chain.announcements.append({"real": COLLECTOR, "call_hash": held["call_hash"], "height": chain.head})
    elif case == "a node behind the block its copies were read gone at":
        chain.head = gone - 1
    elif case == "an execution that paid after its copies were read gone":
        chain.in_block(there, held, signer="5Other", events=paid)
    elif case == "since its copies were read gone, an execution for another payer":
        chain.in_block(there, held, signer="5Other", delegate="5AnotherPayer", events=paid)
    elif case == "since its copies were read gone, an execution that says nothing":
        chain.in_block(there, held, signer="5Other", events=[_SUCCESS])
    elif case == "since its copies were read gone, a transfer to one of its destinations made by hand":
        other = chain.transfer_in(there, "5ColdA", held["transfers"][0]["amount_rao"])
    elif case == "since its copies were read gone, a block that cannot be read":
        chain.unread.add(there)
    elif case == "more blocks to the finalized one than the most read":
        most = chain.head - own
    elif case == "a journal that does not hold the block the copies were read gone at":
        with payer_journal._transaction() as db:
            db.execute("UPDATE payout_batches SET gone_block=NULL")
        held = payer_journal.batch(name)
    elif case == "a batch announced by another payer than the one the chain is read for":
        with payer_journal._transaction() as db:
            db.execute("UPDATE payout_batches SET payer=?", ("5Before",))
        held = payer_journal.batch(name)
    elif case == "no evidence":
        evidence = " "
    else:
        assert case == "a batch that is not waiting"
        name = "no-such-batch"
    head = chain.head
    with pytest.raises(po.PayoutError) as refused:
        asyncio.run(po.settle_on_no_execution(payer_journal, chain, config, name, evidence=evidence,
                                              max_blocks=most))
    for mark, value in (("<batch>", held["batch_id"]), ("<head>", head), ("<gone>", gone), ("<gone-1>", gone - 1),
                        ("<own>", own), ("<there>", there), ("<other>", other), ("<blocks>", head - own + 1),
                        ("<blocks-1>", head - own)):
        why = why.replace(mark, str(value))
    assert "<" not in why and why in str(refused.value)
    assert payer_journal.batches() == [held] and held["state"] == po.BATCH_SUSPENDED
    assert set(_states(payer_journal, obligations).values()) == {ob.RESERVED}


def test_an_execution_that_paid_in_the_episode_is_not_settled_as_paying_nothing(payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    config = _config(payer=PAYER, payer_delay=DAY_BLOCKS)
    obligations, held, paid_in, theirs = _suspended_after_an_execution(payer_journal, chain)
    with pytest.raises(po.PayoutError) as refused:
        asyncio.run(po.settle_on_no_execution(payer_journal, chain, config, held["batch_id"], evidence="read"))
    assert str(refused.value) == (
        f"batch {held['batch_id']}: extrinsic {theirs} of block {paid_in}, signed by 5Stranger, executed its call "
        "and its proxied call succeeded: the batch did not pay nothing. Settle it as landed on that execution "
        f"(reliquary ledger settle {held['batch_id']} --landed --execution-block {paid_in})")
    assert payer_journal.batches()[0]["state"] == po.BATCH_SUSPENDED
    assert set(_states(payer_journal, obligations).values()) == {ob.RESERVED}


def test_a_read_that_nothing_paid_settles_the_batch_it_is_of_as_the_journal_holds_it(payer_journal):
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    config = _config(payer=PAYER, payer_delay=DAY_BLOCKS)
    obligations, batch, own, _ = _doubled(payer_journal, chain)
    _delay_pass(obligations, payer_journal, chain)
    held = payer_journal.batch(batch["batch_id"])
    read = asyncio.run(po.no_execution_paid(held, chain, config, others={}))
    assert read["executions"] == [] and read["batch_id"] == held["batch_id"]
    for bad in ({**read, "batch_id": "another-batch"}, {**read, "call_hash": "0x" + "00" * 32},
                {**read, "call_hash": held["call_hash"].upper()}, {**read, "gone_block": read["gone_block"] + 1},
                {**read, "gone_block": None}, {**read, "executions": [{"block": own + 1}]},
                {**read, "executions": None}, {**read, "detail": " "},
                {k: v for k, v in read.items() if k != "detail"}):
        with pytest.raises(po.PayoutError, match=f"what was read on the chain is not that batch {held['batch_id']}, "
                                                 "as the journal holds it now, paid nothing: read it again"):
            payer_journal.settle_by_hand(held["batch_id"], landed=False, evidence="read", absence=bad)
    # A read that nothing paid does not settle a batch as landed, beside an execution or not.
    execution = {"state": po.BATCH_FINALIZED, "extrinsic_hash": "0x" + "ab" * 32, "detail": "read",
                 "inclusion": po.Inclusion(block_number=own + 1, block_hash="0x01", success=True, events=())}
    with pytest.raises(po.PayoutError, match="is not settled on a read that no execution paid: that read is of a "
                                             "batch that paid nothing"):
        payer_journal.settle_by_hand(held["batch_id"], landed=True, evidence="read", execution=execution,
                                     absence=read)
    with pytest.raises(po.PayoutError, match="--landed --execution-block N"):
        payer_journal.settle_by_hand(held["batch_id"], landed=True, evidence="read", absence=read)
    assert payer_journal.batches() == [held]
    payer_journal.settle_by_hand(held["batch_id"], landed=False, evidence="read", absence=read)
    assert payer_journal.batches()[0]["state"] == po.BATCH_VOID


def test_the_two_blocks_of_an_episode_are_the_journals_or_nothing_is_attached():
    announced = {"batch_id": "b1", "call_hash": "0xab", "announced_block": 40, "gone_block": 90}
    assert po.episode(announced) == (40, 90) and po.episode({**announced, "gone_block": 40}) == (40, 40)
    # The block the log keeps for the announcement that landed is the journal's too.
    logged = {**announced, "announced_block": None,
              "history": [{"stage": "announce", "outcome": "landed", "block_number": 38}]}
    assert po.episode(logged) == (38, 90)
    for batch, why in (({**announced, "announced_block": None}, "does not hold the block its announcement was "
                                                              "finalized in"),
                       ({**announced, "gone_block": None}, "no pass has read every copy of its announcement gone"),
                       ({**announced, "gone_block": 39}, "read it gone at block 39, before it")):
        with pytest.raises(po.PayoutError, match=why):
            po.episode(batch)
    assert po.SCAN_BLOCKS == 3 * po.PAYER_DELAY_BLOCKS == 21_600


class _Blocks:
    """Blocks handed in, as ``read_episode`` reads them: one extrinsic that sets the time, unless told."""

    PLAIN = {"extrinsics": [{"extrinsic_hash": "0x01", "bytes": "0x0401"}], "events": [{"index": 0, **_SUCCESS}]}

    def __init__(self, reads=None, holding=None):
        self.reads, self.holding, self.asked, self.flying, self.most = reads or {}, holding or {}, [], 0, 0

    async def block_read(self, block):
        self.asked.append(block)
        self.flying += 1
        self.most = max(self.most, self.flying)
        await asyncio.sleep(0)
        self.flying -= 1
        return self.reads.get(block, self.PLAIN)

    async def extrinsics_holding(self, block, needles):
        return self.holding.get(block, [])


_CALL = "0x" + b"the call a batch announced".hex()
_SCANNED = {"batch_id": "b1", "call": _CALL, "call_hash": "0x" + "cd" * 32,
            "transfers": [{"coldkey": "5ColdA", "amount_rao": 5}]}


def _scan(chain, *, first=10, last=60, others=None, **kwargs):
    config = _config(payer=PAYER, payer_delay=DAY_BLOCKS)
    return asyncio.run(po.read_episode(_SCANNED, chain, config, first=first, last=last, others=others or {},
                                       **kwargs))


class _Limited(_Blocks):
    """Blocks a node refuses for its rate limit, ``refusals[block]`` times each before it reads them. ``slow``:
    blocks whose read finishes after the others of their group; ``fails``: an error a block's read raises.
    ``log`` holds when each read starts and ends, and each pause the scan takes, in order."""

    def __init__(self, refusals=None, *, log, slow=(), fails=None, **kwargs):
        super().__init__(**kwargs)
        self.refusals, self.slow, self.fails, self.log = dict(refusals or {}), set(slow), fails or {}, log

    async def block_read(self, block):
        self.log.append(("start", block))
        try:
            if block in self.slow:
                for _ in range(5):
                    await asyncio.sleep(0)
            if block in self.fails:
                raise self.fails[block]
            if self.refusals.get(block):
                self.refusals[block] -= 1
                raise po.ChainRateLimited(f"the node refused the read for its rate limit (block {block})")
            return await super().block_read(block)
        finally:
            self.log.append(("end", block))


@pytest.fixture
def pauses(monkeypatch):
    """The scan's pauses, logged instead of waited: ``("pause", seconds)``."""
    log, sleep = [], asyncio.sleep

    async def pause(seconds, *args):
        if seconds:
            log.append(("pause", seconds))
        return await sleep(0)

    monkeypatch.setattr(po.asyncio, "sleep", pause)
    return log


def _finished_before_each_pause(log):
    """Every read started before a pause had ended when the pause began."""
    running = set()
    for what, value in log:
        if what == "start":
            running.add(value)
        elif what == "end":
            running.discard(value)
        elif running:
            return False
    return True


def test_a_group_the_node_refuses_for_its_rate_limit_is_read_again_whole_once_every_read_ended(pauses):
    # Blocks 10 to 25 are a group: 12 is refused twice, 20 once, and 13 ends after both refusals came in.
    chain = _Limited({12: 2, 20: 1}, log=pauses, slow={13})
    assert _scan(chain) == {"first": 10, "last": 60, "blocks": 51, "executions": []}
    assert [entry for entry in pauses if entry[0] == "pause"] == [("pause", 30.0), ("pause", 30.0)]
    assert po.RATE_LIMIT_PAUSE_SECONDS == 30.0 and _finished_before_each_pause(pauses)
    # The whole group is asked three times, the next ones once each, in order: nothing is judged on a group that
    # was not read whole.
    started = [block for what, block in pauses if what == "start"]
    assert started == [*range(10, 26)] * 3 + [*range(26, 61)]
    assert sorted(set(chain.asked)) == list(range(10, 61))


def test_a_scan_stops_at_the_tenth_refusal_in_a_row_and_settles_nothing(pauses):
    assert po.RATE_LIMIT_REFUSALS == 10
    with pytest.raises(po.PayoutError) as stopped:
        _scan(_Limited({30: 10}, log=pauses))
    assert str(stopped.value) == ("batch b1: blocks 26 to 41: the node refused the read for its rate limit 10 times "
                                  "in a row, 30 s apart. Nothing is settled: run the command again later, or on a "
                                  "node without that limit")
    assert isinstance(stopped.value.__cause__, po.ChainRateLimited)
    assert [entry for entry in pauses if entry[0] == "pause"] == [("pause", 30.0)] * 9
    assert _finished_before_each_pause(pauses)
    # Nine in a row are waited out, and each group counts its own.
    del pauses[:]
    assert _scan(_Limited({12: 9, 30: 9}, log=pauses))["blocks"] == 51
    assert sum(1 for entry in pauses if entry[0] == "pause") == 18


def test_an_error_that_is_not_the_rate_limit_stops_the_scan_at_once(pauses):
    failing = po.ChainReadError("block 14 could not be fetched")
    with pytest.raises(po.ChainReadError, match="block 14 could not be fetched") as stopped:
        _scan(_Limited({12: 1}, log=pauses, slow={13}, fails={14: failing}))
    # Raised before the refusal of the same group, with no pause and once every read of the group ended.
    assert stopped.value is failing and not isinstance(stopped.value, po.ChainRateLimited)
    assert [entry for entry in pauses if entry[0] == "pause"] == []
    assert {block for what, block in pauses if what == "start"} == {block for what, block in pauses if what == "end"}


def test_a_block_holding_the_call_that_the_node_refuses_to_read_decoded_is_read_again(pauses):
    carrier = {"extrinsics": [{"extrinsic_hash": "0x01", "bytes": "0x0401"},
                              {"extrinsic_hash": "0xAB", "bytes": "0x" + (b"\x84 x " + bytes.fromhex(_CALL[2:])).hex()}],
               "events": [{"index": 0, **_SUCCESS}]}
    plain = {"extrinsic_hash": "0xAB", "signer": "5Any", "call": po.CALL_EXECUTE, "delegate": PAYER,
             "real": COLLECTOR, "bytes": carrier["extrinsics"][1]["bytes"],
             "inclusion": po.Inclusion(block_number=12, block_hash="0x0c", success=True,
                                       events=(_executed({"Ok": ()}), _SUCCESS))}

    class Refused(_Blocks):
        def __init__(self):
            super().__init__({12: carrier}, {12: [plain]})
            self.refused = 2

        async def extrinsics_holding(self, block, needles):
            if self.refused:
                self.refused -= 1
                raise po.ChainRateLimited("the node refused the read for its rate limit")
            return await super().extrinsics_holding(block, needles)

    chain = Refused()
    # The execution is found once, the block's decoded read asked three times.
    assert _scan(chain)["executions"] == [{"block": 12, "extrinsic_hash": "0xab", "signer": "5Any"}]
    assert pauses == [("pause", 30.0), ("pause", 30.0)] and chain.asked == list(range(10, 61))


def test_every_block_of_an_episode_is_read_once_in_groups_and_no_more_than_asked():
    chain = _Blocks()
    assert _scan(chain) == {"first": 10, "last": 60, "blocks": 51, "executions": []}
    # Each block once, in order, at most a group of them at a time.
    assert chain.asked == list(range(10, 61)) and chain.most == po.SCAN_GROUP == 16
    one = _Blocks()
    assert _scan(one, first=7, last=7) == {"first": 7, "last": 7, "blocks": 1, "executions": []} and one.asked == [7]
    whole = _Blocks()
    assert _scan(whole, first=1, last=po.SCAN_GROUP)["blocks"] == po.SCAN_GROUP
    assert whole.asked == list(range(1, po.SCAN_GROUP + 1)) and whole.most == po.SCAN_GROUP
    # The most blocks read is a bound on all of them, checked before any is fetched.
    exact = _Blocks()
    assert _scan(exact, max_blocks=51)["blocks"] == 51
    for most, why in ((50, "51 blocks are to be read (blocks 10 to 60) to tell which executions of its call paid, "
                           "more than 50. Run the command again with --scan-blocks 51"),
                      (0, "more than 0"), (-1, "the most blocks to read is a whole number >= 0, got -1"),
                      (1.5, "the most blocks to read is a whole number >= 0, got 1.5"),
                      (True, "the most blocks to read is a whole number >= 0, got True"),
                      (None, "the most blocks to read is a whole number >= 0, got None")):
        refused = _Blocks()
        with pytest.raises(po.PayoutError) as said:
            _scan(refused, max_blocks=most)
        assert why in str(said.value) and refused.asked == []


@pytest.mark.parametrize("read", [
    {}, {"extrinsics": [], "events": [{"index": None, **_SUCCESS}]},
    {"extrinsics": [{"extrinsic_hash": "0x01", "bytes": "0x0401"}], "events": []},
    {"extrinsics": "0x0401", "events": [{"index": 0, **_SUCCESS}]},
    {"extrinsics": [{"extrinsic_hash": "0x01", "bytes": "0x0401"}], "events": None},
])
def test_a_block_that_does_not_read_as_a_block_with_its_events_stops_the_scan(read):
    with pytest.raises(po.ChainReadError, match="block 12 does not read as a block with its extrinsics and its "
                                                "events"):
        _scan(_Blocks({12: read}))


def test_what_a_scan_takes_as_a_transfer_of_the_collectors_stake_to_a_destination():
    def block(*events, carried=b""):
        return {"extrinsics": [{"extrinsic_hash": "0x01", "bytes": "0x0401"},
                               {"extrinsic_hash": "0xAB", "bytes": "0x" + (b"\x84 x " + carried).hex()}],
                "events": [{"index": 0, **_SUCCESS}, *events]}

    def moved(index, attributes):
        return {"index": index, "module": "SubtensorModule", "event": "StakeTransferred", "attributes": attributes}

    # Not a transfer of the collector's stake to one of the batch's destinations: nothing to explain.
    for attributes in ([COLLECTOR, "5ColdB", COLLECTOR_HOT, 81, 81, 5], ["5Friend", "5ColdA", COLLECTOR_HOT, 81, 81, 5],
                       {"origin_coldkey": "5Friend", "destination_coldkey": "5ColdA"}):
        assert _scan(_Blocks({12: block(moved(1, attributes))}))["executions"] == []
    assert _scan(_Blocks({12: block({"index": 1, "module": "SubtensorModule", "event": "AlphaBurned",
                                     "attributes": [COLLECTOR, "5ColdA"]})}))["executions"] == []
    # One that is, by an extrinsic that paid another batch of this journal (whatever the case of its hash),
    # where the block shows that payment as the journal holds it: in this block, once, successful, the transfers
    # of that batch.
    theirs, done = moved(1, [COLLECTOR, "5ColdA", COLLECTOR_HOT, 81, 81, 5]), {"index": 1, **_SUCCESS}
    another = {"batch_id": "another-batch", "block_number": 12, "transfers": [{"coldkey": "5ColdA", "amount_rao": 5}]}
    assert _scan(_Blocks({12: block(theirs, done)}), others={"0xAb": another})["executions"] == []
    # Where the block does not, that transfer is not told apart from a payment of this batch.
    twice = block(theirs, done)
    twice["extrinsics"].append(dict(twice["extrinsics"][1]))
    for read, payment, why in (
            (block(theirs, done), {**another, "block_number": 11},
             "the journal holds that payment in block 11, not in this one"),
            (block(theirs, done), {**another, "block_number": None},
             "the journal holds that payment in block None, not in this one"),
            (block(theirs, done), {**another, "transfers": [{"coldkey": "5ColdB", "amount_rao": 5}]},
             "its events in this block are not that batch's transfers (StakeTransferred destinations {'5ColdA': 1} "
             "differ from the batch's {'5ColdB': 1})"),
            (block(theirs, done), {**another, "transfers": []}, "the journal holds no transfer of that batch"),
            (block(theirs), another, "its events in this block do not say that it succeeded"),
            (block(theirs, {"index": 1, **_FAILED}), another, "its events in this block do not say that it succeeded"),
            (block(theirs, {"index": 0, **_SUCCESS}), another, "its events in this block do not say that it succeeded"),
            (block(theirs, done, moved(1, [COLLECTOR, "5ColdA", COLLECTOR_HOT, 81, 81, 5])), another,
             "its events in this block are not that batch's transfers (StakeTransferred destinations {'5ColdA': 2} "
             "differ from the batch's {'5ColdA': 1})"),
            (twice, another, "this block holds it 2 times")):
        with pytest.raises(po.PayoutError) as said:
            _scan(_Blocks({12: read}), others={"0xab": payment})
        assert str(said.value) == (
            "batch b1: block 12 holds a transfer of the collector's stake to 5ColdA, one of its destinations, made by "
            f"extrinsic 0xab, the payment this journal holds for batch another-batch, and {why}. It may have paid "
            "the batch: a person reads that block, and the batch stays as it is")
    # One that no such extrinsic explains, or that belongs to none the block holds.
    with pytest.raises(po.PayoutError, match="made by extrinsic 0xab, which is neither an execution of its call "
                                             "that paid nor the payment of another batch of this journal"):
        _scan(_Blocks({12: block(theirs, done)}))
    for index in (None, 2, -1, True, "1"):
        with pytest.raises(po.PayoutError, match="block 12 holds a transfer of the collector's stake to 5ColdA, "
                                                 "one of its destinations, that belongs to no extrinsic"):
            _scan(_Blocks({12: block(moved(index, [COLLECTOR, "5ColdA", COLLECTOR_HOT, 81, 81, 5]), done)}),
                  others={"0xab": another})
    # One whose accounts cannot be read.
    for attributes in ([COLLECTOR], None, {"origin_coldkey": COLLECTOR}, {"destination_coldkey": "5ColdA"}, "0x00"):
        with pytest.raises(po.PayoutError, match="a StakeTransferred event of block 12 could not be read"):
            _scan(_Blocks({12: block(moved(1, attributes))}))
    # A block whose bytes hold the call, and which, read again decoded, does not hold the same extrinsics.
    carrier = block(carried=bytes.fromhex(_CALL[2:]))
    with pytest.raises(po.ChainReadError, match="block 12, read twice, does not hold the same extrinsics with the "
                                                "batch's call"):
        _scan(_Blocks({12: carrier}))
    plain = {"extrinsic_hash": "0xAB", "signer": "5Any", "call": po.CALL_EXECUTE, "delegate": PAYER,
             "real": COLLECTOR, "bytes": carrier["extrinsics"][1]["bytes"],
             "inclusion": po.Inclusion(block_number=12, block_hash="0x0c", success=True,
                                       events=(_executed({"Ok": ()}), _SUCCESS))}
    assert _scan(_Blocks({12: carrier}, {12: [plain]}))["executions"] == [
        {"block": 12, "extrinsic_hash": "0xab", "signer": "5Any"}]
    # ... nor one that holds more of them, or another.
    with pytest.raises(po.ChainReadError, match="read twice"):
        _scan(_Blocks({12: carrier}, {12: [plain, {**plain, "extrinsic_hash": "0xcd"}]}))
    with pytest.raises(po.ChainReadError, match="read twice"):
        _scan(_Blocks({12: carrier}, {12: [{**plain, "extrinsic_hash": "0xcd"}]}))
    # The same execution, when it is another batch's payment as the journal holds it: left out. Where the block
    # does not show it so, what it paid is not told apart.
    paying = block(theirs, done, carried=bytes.fromhex(_CALL[2:]))
    assert _scan(_Blocks({12: paying}, {12: [plain]}), others={"0xab": another})["executions"] == []
    for read, payment, why in ((paying, {**another, "block_number": 13},
                                "the journal holds that payment in block 13, not in this one"),
                               (carrier, another, "its events in this block do not say that it succeeded")):
        with pytest.raises(po.PayoutError) as said:
            _scan(_Blocks({12: read}, {12: [plain]}), others={"0xab": payment})
        assert str(said.value) == (
            "batch b1: extrinsic 0xab of block 12, signed by 5Any, holds its call and is the payment this journal "
            f"holds for batch another-batch, and {why}: what it paid is not told apart from here. A person reads that "
            "block, and the batch stays as it is")
    # A payer the journal does not name executes nothing as a plain execution.
    with pytest.raises(po.PayoutError, match="holds its call and is not a plain execution of it"):
        asyncio.run(po.read_episode(_SCANNED, _Blocks({12: carrier}, {12: [{**plain, "delegate": None}]}),
                                    _config(), first=12, last=12, others={}))


def test_the_proof_of_an_execution_is_asked_of_a_batch_whose_row_holds_no_execution_and_of_no_other(payer_journal):
    assert po.needs_execution_proof({"call_hash": "0xab", "stage": "withdraw", "suspend": None})
    assert po.needs_execution_proof({"call_hash": "0xab", "stage": None, "suspend": "its call stood twice"})
    assert po.needs_execution_proof({"call_hash": "0xab", "stage": "withdraw", "suspend": "its call stood twice"})
    # Its own execution is in its row: settled on what was read of that one.
    assert not po.needs_execution_proof({"call_hash": "0xab", "stage": "execute", "suspend": "its call stood twice"})
    assert not po.needs_execution_proof({"call_hash": "0xab", "stage": None, "suspend": None})
    assert not po.needs_execution_proof({"call_hash": "0xab", "stage": "announce", "suspend": None})
    # A batch that was never announced has no execution of an announcement.
    assert not po.needs_execution_proof({"call_hash": None, "stage": "withdraw", "suspend": "why"})
    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations, held, paid_in, theirs = _suspended_after_an_execution(payer_journal, chain)
    execution = {"state": po.BATCH_FINALIZED, "extrinsic_hash": theirs, "detail": "read", "consumed": [paid_in - 9],
                 "inclusion": po.Inclusion(block_number=paid_in, block_hash="0x01", success=True, events=())}
    # An execution proves that a batch landed, not that it paid nothing.
    with pytest.raises(po.PayoutError, match="an execution proves that a batch landed"):
        payer_journal.settle_by_hand(held["batch_id"], landed=False, evidence="read", execution=execution)
    # What is handed as an execution that paid has a hash and was read as paid.
    for bad in ({**execution, "extrinsic_hash": " "}, {**execution, "state": po.BATCH_FAILED},
                {**execution, "state": po.BATCH_UNKNOWN}):
        with pytest.raises(po.PayoutError, match="an execution that paid has a hash, and was read as paid"):
            payer_journal.settle_by_hand(held["batch_id"], landed=True, evidence="read", execution=bad)
    # And the blocks of the announcements it consumed: one or more, each before its own.
    for consumed in (None, [], (), [paid_in], [paid_in + 1], [-1], [float(paid_in - 9)], [True], [str(paid_in - 9)],
                     [paid_in - 9, None], "12"):
        with pytest.raises(po.PayoutError, match="an execution that paid consumed one announcement or more, each in "
                                                 "a block before its own: the blocks of those it consumed are not "
                                                 "told"):
            payer_journal.settle_by_hand(held["batch_id"], landed=True, evidence="read",
                                         execution={**execution, "consumed": consumed})
    with pytest.raises(po.PayoutError, match="the blocks of those it consumed are not told"):
        payer_journal.settle_by_hand(held["batch_id"], landed=True, evidence="read",
                                     execution={**execution, "inclusion": None})
    assert payer_journal.batches()[0]["state"] == po.BATCH_SUSPENDED
    # Events that are not the batch's transfers: paid, not as planned. A person checks, then settles it on
    # what was read of that execution, which its row now holds.
    payer_journal.settle_by_hand(held["batch_id"], landed=True, evidence="read",
                                 execution={**execution, "state": po.BATCH_MISMATCH})
    (settled,) = payer_journal.batches()
    assert (settled["state"], settled["stage"], settled["extrinsic_hash"]) == (po.BATCH_MISMATCH, po.STAGE_EXECUTE, theirs)
    assert settled["consumed_blocks"] == [paid_in - 9]
    assert set(_states(payer_journal, obligations).values()) == {ob.FINALIZED}
    with pytest.raises(po.PayoutError, match="its row holds its own extrinsic"):
        payer_journal.settle_by_hand(held["batch_id"], landed=True, evidence="read", execution=execution)
    payer_journal.settle_by_hand(held["batch_id"], landed=True, evidence="the stake went to 5ColdA: block read")
    assert payer_journal.batches()[0]["state"] == po.BATCH_FINALIZED


def test_the_settle_command_reads_the_execution_that_paid_on_the_chain(tmp_path, monkeypatch, payer_journal):
    from typer.testing import CliRunner

    from reliquary.ledger import cli

    chain = DelayChain(stake_rao=10**12, owners=OWNERS)
    obligations, held, paid_in, theirs = _suspended_after_an_execution(payer_journal, chain)
    payer_journal.close()
    asked = {}

    async def fake_subtensor(network):
        asked["network"] = network
        return object()

    async def closed(subtensor):
        asked["closed"] = True

    def fake_chain(subtensor, **kwargs):
        asked["chain"] = kwargs
        return chain

    monkeypatch.setattr(cli, "_subtensor", fake_subtensor)
    monkeypatch.setattr(cli, "_payout_chain", fake_chain)
    monkeypatch.setattr("reliquary.infrastructure.chain.close_subtensor", closed)
    base = ["settle", held["batch_id"], "--evidence", "read on the chain", "--journal", str(payer_journal.path)]

    def said_by(result):
        """What the command printed, on one line, as plain words: a terminal that has colours (CI's) puts an
        error in a frame, and each option's name in colours of its own."""
        return " ".join(re.sub(r"[│╭╮╰╯─]", " ", re.sub(r"\x1b\[[0-9;]*m", "", result.output)).split())

    # Without the block of the execution, as landed: refused, and the command says what to give.
    refused = CliRunner().invoke(cli.ledger_app, [*base, "--landed"])
    assert refused.exit_code != 0 and "--landed --execution-block N" in said_by(refused)
    assert asked == {}
    # The block goes with --landed, and with the collector's hotkey.
    for extra, said in ((["--not-landed", "--execution-block", str(paid_in)], "it goes with --landed"),
                        (["--landed", "--execution-block", str(paid_in)], "name the collector's hotkey")):
        wrong = CliRunner().invoke(cli.ledger_app, [*base, *extra])
        assert wrong.exit_code != 0 and said in said_by(wrong) and asked == {}
    # A block that does not prove it settles nothing.
    wrong = CliRunner().invoke(cli.ledger_app, [*base, "--landed", "--execution-block", str(paid_in + 1),
                                                "--collector-hotkey", COLLECTOR_HOT])
    assert wrong.exit_code != 0 and "holds 0 plain execution(s)" in said_by(wrong)
    assert asked.pop("closed") is True
    # The most blocks it reads: fewer than the batch's episode settles nothing, and the command says how many.
    episode = held["gone_block"] - po.announced_in(held) + 1
    proved = [*base, "--landed", "--execution-block", str(paid_in), "--collector-hotkey", COLLECTOR_HOT]
    short = CliRunner().invoke(cli.ledger_app, [*proved, "--scan-blocks", str(episode - 1)])
    assert short.exit_code != 0 and asked.pop("closed") is True
    assert f"more than {episode - 1}. Run the command again with --scan-blocks {episode}" in said_by(short)
    none = CliRunner().invoke(cli.ledger_app, [*proved, "--scan-blocks", "0"])
    assert none.exit_code != 0 and "--scan-blocks is a number of blocks, at least 1" in said_by(none)
    assert "closed" not in asked
    reopened = po.Journal(payer_journal.path)
    assert reopened.batches()[0]["state"] == po.BATCH_SUSPENDED
    # The payer the chain is read for is the one that announced the batch, also when the journal's is another
    # since: an execution as an announcement of the journal's present payer is not this batch's.
    with reopened._transaction() as db:
        db.execute("UPDATE payout_batches SET payer=?", ("5Before",))
    reopened.close()
    before = CliRunner().invoke(cli.ledger_app, proved)
    assert before.exit_code != 0 and asked["chain"]["payer"] == "5Before" and asked.pop("closed") is True
    assert ("holds 0 plain execution(s) of the batch's call as an announcement of payer 5Before for the "
            "collector's coldkey") in said_by(before)
    reopened = po.Journal(payer_journal.path)
    with reopened._transaction() as db:
        db.execute("UPDATE payout_batches SET payer=?", (PAYER,))
    reopened.close()
    result = CliRunner().invoke(cli.ledger_app, [*proved, "--network", "an-archive", "--scan-blocks", str(episode)])
    assert result.exit_code == 0, result.output
    # The collector's coldkey, the subnet and the payer are the journal's own.
    assert asked == {"network": "an-archive", "closed": True,
                     "chain": {"netuid": 81, "collector_coldkey": COLLECTOR, "collector_hotkey": COLLECTOR_HOT,
                               "payer": PAYER}}
    said = said_by(result)
    assert f"batch {held['batch_id']} settled as landed (paid as planned), on extrinsic {theirs} of block {paid_in}" in said
    assert "The next receipt lists it with that execution" in said
    reopened = po.Journal(payer_journal.path)
    (settled,) = reopened.batches()
    assert (settled["state"], settled["extrinsic_hash"], settled["block_number"]) == (po.BATCH_FINALIZED, theirs, paid_in)
    assert set(_states(reopened, obligations).values()) == {ob.RECONCILED}
    reopened.close()

