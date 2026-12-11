"""The collector's surplus burn: burn_alpha of its stake beyond what it owes
collector-rail work (whatever its age), what that work awaiting audit may
owe, each rail's work periods to come (at its recent pay), what is in flight
and its reserve, at most a cap per real UTC day; once,
on the owner's confirmed amount; a dry run by default; nothing at all when
what is owed cannot be known. And the read-only collector status a tier
release is checked against."""

from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import replace
from datetime import date
from types import SimpleNamespace

import pytest

from reliquary.ledger import obligations as ob
from reliquary.ledger import payout as po
from reliquary.ledger import surplus as sp
from reliquary.validator import corpus_periods as cp
from tests.unit.test_ledger_payout import (
    COLLECTOR,
    COLLECTOR_HOT,
    DAY_BLOCKS,
    NOW,
    OWNERS,
    PAID,
    PAYER,
    WORK,
    DelayChain,
    FakeChain,
    FakeDelaySigner,
    FakeProxySigner,
    FakeSigner,
    ProxyChain,
    _config,
    _delay_pass,
    _ledger,
    _pass,
)
from tests.unit.test_ledger_payout import _named_accounts  # noqa: F401  (autouse fixture: named accounts)

ALPHA = 10**9


@pytest.fixture()
def journal(tmp_path):
    handle = po.Journal(tmp_path / "payout.sqlite")
    handle.initialise(collector_coldkey=COLLECTOR, netuid=81, nonce=0, reason="a first journal")
    yield handle
    handle.close()


# A rail whose work periods keep nothing: what the tests of the detail (owed, awaiting audit, in flight) give
# their rails, so that the detail alone decides.
NO_PERIODS = sp.RailBound(first=WORK, last=WORK - 1, per_period_rao=0)


def _burn(journal, chain, *, obligations=(), cap=5 * ALPHA, execute=True, confirm="dry run", reserve=0,
          collector=(PAID,), now=NOW, wait_seconds=600.0, unsettled=0, cannot_know=(), signer=None, bounds=None):
    """One burn at ``now``, the clock reading ``now`` too; executing confirms
    the amount a dry run just printed and marks what its receipt reports.
    ``bounds``: each rail's ``RailBound``; by default none keeps anything."""
    clock = SimpleNamespace(t=float(now))
    if bounds is None:
        bounds = {task: NO_PERIODS for task in po.collector_rails(collector)}

    async def sleep(seconds):
        clock.t += seconds
        chain.head += 5

    def run(execute, confirm_rao):
        return asyncio.run(sp.run_burn(
            obligations, journal=journal, chain=chain, config=_config(reserve_rao=reserve),
            collector_tasks=collector, now=now, cap_rao=cap, unsettled=unsettled, bounds=bounds,
            cannot_know=cannot_know,
            execute=execute, signer=(signer or FakeSigner()) if execute else None, confirm_rao=confirm_rao,
            wait_seconds=wait_seconds, poll_seconds=12.0, clock=lambda: clock.t, sleep=sleep))

    if execute and confirm == "dry run":
        confirm = run(False, None)["planned_rao"]
    receipt = run(execute, confirm if execute else None)
    if execute and not journal.read_only:
        journal.mark_receipted(receipt["reported_batch_ids"])
    return receipt


def test_a_dry_run_shows_the_surplus_and_burns_nothing(tmp_path):
    path = tmp_path / "payout.sqlite"
    chain = FakeChain(stake_rao=20 * ALPHA, owners=OWNERS)
    journal = po.Journal(path, read_only=True)
    receipt = _burn(journal, chain, execute=False, reserve=3 * ALPHA)
    journal.close()
    assert receipt["mode"] == po.MODE_DRY_RUN and not path.exists() and chain.submitted == []
    assert receipt["surplus_rao"] == 17 * ALPHA and receipt["planned_rao"] == 5 * ALPHA   # held to the cap
    assert receipt["burned"]["rao"] == 0 and "not initialised" in receipt["stopped"]


def test_a_burn_happens_once_on_the_confirmed_amount(journal):
    chain = FakeChain(stake_rao=20 * ALPHA, owners=OWNERS)
    for wrong in (None, 5 * ALPHA - 1):
        stopped = _burn(journal, chain, confirm=wrong)
        assert stopped["stopped"] and f"--confirm-rao {5 * ALPHA}" in stopped["stopped"] and not chain.submitted
    done = _burn(journal, chain, confirm=5 * ALPHA)
    assert done["burned"]["rao"] == 5 * ALPHA and chain.stake == 15 * ALPHA
    (batch,) = journal.batches()
    assert batch["kind"] == po.KIND_BURN and batch["state"] == po.BATCH_FINALIZED and "AlphaBurned" in batch["detail"]
    # The cap is per UTC day: run again the same day, nothing is left of it.
    again = _burn(journal, chain, cap=5 * ALPHA)
    assert again["burned_today_rao"] == 5 * ALPHA and again["planned_rao"] == 0
    assert len(chain.submitted) == 1 and chain.stake == 15 * ALPHA
    # A higher cap the same day burns only what it adds.
    more = _burn(journal, chain, cap=7 * ALPHA)
    assert more["burned"]["rao"] == 2 * ALPHA and chain.stake == 13 * ALPHA


def test_the_cap_is_the_clocks_day_never_a_day_given(journal):
    chain = FakeChain(stake_rao=20 * ALPHA, owners=OWNERS)
    _burn(journal, chain, cap=5 * ALPHA)
    # An execution as of yesterday is refused: it would open yesterday's cap again.
    with pytest.raises(po.PayoutError):
        asyncio.run(sp.run_burn((), journal=journal, chain=chain, config=_config(), collector_tasks=(PAID,),
                                now=NOW - 86_400, cap_rao=5 * ALPHA, execute=True, signer=FakeSigner(),
                                confirm_rao=5 * ALPHA, clock=lambda: NOW))
    assert len(chain.submitted) == 1
    # A dry run may preview yesterday: its cap is yesterday's, nothing of today's is spent there.
    preview = _burn(journal, chain, cap=5 * ALPHA, execute=False, now=NOW - 86_400)
    assert preview["burned_today_rao"] == 0 and preview["pass_day"] == "2026-11-27"


def test_what_collector_rail_work_is_owed_is_never_burned(journal):
    obligations = _ledger({PAID: {"5A": 0.01, "5B": 0.02}})
    owed = sum(o.amount_rao for o in obligations)
    chain = FakeChain(stake_rao=owed + 2 * ALPHA, owners=OWNERS)
    receipt = _burn(journal, chain, obligations=obligations, cap=100 * ALPHA, execute=False)
    assert receipt["owed_rao"] == owed and receipt["planned_rao"] == 2 * ALPHA
    # Once paid, it is owed no more.
    _pass(obligations, journal, chain)
    after = _burn(journal, chain, obligations=obligations, cap=100 * ALPHA, execute=False)
    assert after["owed_rao"] == 0 and after["planned_rao"] == 2 * ALPHA


def test_owed_is_net_of_a_contract_orders_offsets(tmp_path, monkeypatch, journal):
    """The surplus reads the ledger the payer pays: what a closing takes is never owed, so it is burned."""
    import os

    from reliquary.infrastructure.corpus_closing_store import CLOSING_SCHEMA
    from reliquary.ledger import cli, sources
    from tests.unit.test_ledger_payout import _ceilings

    async def read(**_):
        return sources.RegistryView(ceilings=_ceilings(PAID), pay_ceilings={}, floored=[], collector_tasks=[PAID],
                                    collector_from={PAID: 0}, contract_tasks=(PAID,), retired_tasks=(PAID,))
    monkeypatch.setattr(sources, "read_registry_ceilings", read)
    root = tmp_path / "archives"
    (root / PAID).mkdir(parents=True)
    (root / "closings").mkdir()
    settled = cp.period_end(WORK) + 600
    doc = {"task_id": PAID, "job_id": PAID, "work_period": WORK, "rewards_by_hotkey": {"5A": 0.01}, "cap": 0.5,
           "budget": 0.5, "max_price_per_token": 1e-8, "pricing": "contract", "settled_at": settled}
    (root / PAID / f"{WORK:010d}-{WORK + 1:010d}.json").write_text(json.dumps(doc))
    closing = root / "closings" / f"{PAID}.json"
    body = {"schema": CLOSING_SCHEMA, "task_id": PAID, "residual_debts_by_hotkey": {"5A": 0.002}}

    def owed(closed_at):
        closing.write_text(json.dumps({**body, "closed_at": closed_at}))
        os.utime(closing, (settled - 9_000, settled - 9_000))     # a file's time proves nothing
        ledger, rails, _, _ = asyncio.run(cli._collector_ledger(
            now=NOW, pay_day=date(2026, 11, 28), terms=ob.PayTerms(), archives=str(root), prices="registry",
            api=None, history_days=0, only_collector=True))
        (obligation,) = ledger.obligations
        return obligation, sp.owed_rao(ledger.obligations, journal, rails, NOW), ledger.contract_holds

    net, owed_net, holds = owed(settled + 3_000)
    assert net.offset_rao > 0 and net.amount_rao == net.gross_rao - net.offset_rao
    assert owed_net == net.amount_rao and holds == {}
    # A closing written after the surplus's time is not read yet: the order is held, and its whole pay owed.
    gross, owed_gross, holds = owed(NOW + 1)
    assert gross.offset_rao == 0 and owed_gross == gross.amount_rao == net.gross_rao
    assert holds == {PAID: ob.CLOSING_MISSING}


def test_owed_counts_due_journal_rows_the_ledger_no_longer_lists_and_the_larger_amount(journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = FakeChain(stake_rao=50 * ALPHA, owners=OWNERS, on_submit="fail")
    _pass(obligations, journal, chain)                    # refused once: due again, in the journal
    amount = obligations[0].amount_rao
    assert sp.owed_rao([], journal, (PAID,), NOW) == amount
    assert sp.owed_rao([replace(obligations[0], amount_rao=amount // 2)], journal, (PAID,), NOW) == amount
    assert sp.owed_rao([replace(obligations[0], amount_rao=amount * 2)], journal, (PAID,), NOW) == amount * 2
    # Work before the rail's first period is the weights' to pay: not owed.
    assert sp.owed_rao(_ledger({PAID: {"5B": 0.01}}, work=WORK - 1), journal, {PAID: WORK}, NOW) == amount
    # Each is owed for its own work period, the one the journal holds: so it is split at the window like any other.
    assert sp.owed_by_period([], journal, (PAID,), NOW) == {(PAID, WORK): amount}


def test_native_rail_work_is_not_owed_by_the_collector(journal):
    obligations = _ledger({"order-gen-native": {"5A": 0.05}})
    chain = FakeChain(stake_rao=3 * ALPHA, owners=OWNERS)
    receipt = _burn(journal, chain, obligations=obligations, cap=100 * ALPHA, execute=False)
    assert receipt["owed_rao"] == 0 and receipt["planned_rao"] == 3 * ALPHA


def test_work_awaiting_audit_is_held_back_at_its_period_ceiling():
    now = cp.period_end(WORK + 3) - 60                      # inside work period WORK + 3
    held, unbounded = sp.unsettled_rao({PAID: WORK, "order-b": WORK + 2}, [(PAID, WORK), (PAID, WORK + 2)],
                                       period_ceilings={PAID: 0.05, "order-b": 0.1}, rates={PAID: 100.0}, now=now,
                                       days=1)
    # PAID: periods WORK+1 and WORK+3 have no archive; order-b has no frozen rate to bound it.
    assert held == 2 * ob.amount_rao(0.05, 100.0) and unbounded == ["order-b"]
    assert sp.unsettled_by_task({PAID: WORK}, [(PAID, WORK), (PAID, WORK + 2)], period_ceilings={PAID: 0.05},
                                rates={PAID: 100.0}, now=now, days=1) == ({PAID: held}, [])
    chain = FakeChain(stake_rao=20 * ALPHA, owners=OWNERS)
    snapshot = po.Journal(":memory:", read_only=True)
    receipt = _burn(snapshot, chain, execute=False, cap=100 * ALPHA, unsettled=held)
    assert receipt["unsettled_rao"] == held and receipt["surplus_rao"] == 20 * ALPHA - held


def test_nothing_is_burned_when_what_is_owed_cannot_be_known(journal):
    chain = FakeChain(stake_rao=20 * ALPHA, owners=OWNERS)
    receipt = _burn(journal, chain, cannot_know=["the task registry is not in the bucket"], confirm=5 * ALPHA)
    assert "cannot be known" in receipt["stopped"] and chain.submitted == [] and journal.batches() == []


# -- what a rail keeps: owed before the window, the window, the periods to come ----------------------------------------


def _owes(task, work, rao, *, earned=None):
    return SimpleNamespace(task_id=task, work_period=work, amount_rao=rao,
                           earned_at=cp.period_end(work) + 600 if earned is None else earned)


def test_a_tasks_recent_pay_is_the_most_one_period_of_the_window_owed_every_part_together():
    now = cp.period_end(WORK + 20) - 60                      # inside work period WORK + 20; a window of a day
    first = sp.window_from(now, 1.0)
    assert first == cp.period_of(now - 86_400) == WORK
    owes = [
        _owes(PAID, WORK, 5), _owes(PAID, WORK, 4),           # two parts (or two hotkeys) of one period: 9
        _owes(PAID, WORK + 3, 8),
        _owes(PAID, WORK - 1, 50),                            # before the window
        _owes(PAID, WORK + 21, 60, earned=now - 1),           # a period after the clock's
        _owes(PAID, WORK + 5, 70, earned=now + 1),            # settled after the clock
        _owes("order-b", WORK + 2, 3), _owes("order-b", WORK + 1, 1),
        _owes("order-c", WORK + 1, 3),                        # before its rail's first
        _owes("order-native", WORK, 90),                      # not on the rail
    ]
    rails = {PAID: WORK - 5, "order-b": WORK, "order-c": WORK + 2, "order-d": WORK}
    assert sp.recent_most(owes, rails, now=now, days=1.0) == {PAID: 9, "order-b": 3}
    # The clock's own period counts; a window of no days is that period alone.
    assert sp.recent_most([_owes(PAID, WORK + 20, 2, earned=now - 1)], rails, now=now, days=0.0) == {PAID: 2}
    assert sp.recent_most(owes, rails, now=now, days=0.0) == {}


def test_the_periods_to_come_are_kept_at_the_tasks_recent_pay_never_past_its_ceiling():
    now = cp.period_end(WORK + 3) - 60                      # inside work period WORK + 3
    known = {"period_ceilings": {PAID: 0.05}, "rates": {PAID: 100.0}}
    most = ob.amount_rao(0.05, 100.0) + 1
    bounds, unbounded = sp.rail_bounds({PAID: WORK, "order-b": WORK + 2, "order-c": WORK},
                                       period_ceilings={PAID: 0.05, "order-b": 0.1},
                                       rates={PAID: 100.0, "order-c": 100.0}, now=now, days=1.0)
    # From the period after the clock's to two days ahead, twenty periods a day. With no recent pay read, at the
    # ceiling, one rao a period above it at the rate. order-b has no frozen rate, order-c no cap: nothing bounds them.
    assert bounds == {PAID: sp.RailBound(first=WORK + 4, last=WORK + 43, per_period_rao=most, window_from=WORK,
                                         basis=sp.BASIS_CEILING)}
    assert unbounded == ["order-b", "order-c"]
    recent = sp.rail_bounds({PAID: WORK}, now=now, recent={PAID: 7}, **known)[0][PAID]
    assert (recent.per_period_rao, recent.basis) == (7, sp.BASIS_RECENT)
    assert sp.rail_bounds({PAID: WORK}, now=now, recent={PAID: most + 5}, **known)[0][PAID].per_period_rao == most
    assert sp.rail_bounds({PAID: WORK}, now=now, recent={PAID: 0}, **known)[0][PAID].per_period_rao == 0
    # The window starts where the rail does when it is younger than the window.
    assert sp.rail_bounds({PAID: WORK}, now=now, **known)[0][PAID].window_from == WORK
    # No day ahead: no period to come.
    none = sp.rail_bounds({PAID: WORK}, now=now, ahead_days=0, **known)[0][PAID]
    assert (none.first, none.last) == (WORK + 4, WORK + 3)
    # A rail whose first period is still to come is kept from it.
    assert sp.rail_bounds({PAID: WORK + 10}, now=now, **known)[0][PAID].first == WORK + 10
    # A task named without its first period: from the period after the clock's.
    named = sp.rail_bounds((PAID,), now=now, days=1.0, **known)[0][PAID]
    assert (named.first, named.window_from) == (WORK + 4, sp.window_from(now, 1.0))
    for bad in (-1, float("nan"), float("inf"), True):
        with pytest.raises(po.PayoutError):
            sp.rail_bounds({PAID: WORK}, now=now, ahead_days=bad, **known)
        with pytest.raises(po.PayoutError):
            sp.rail_bounds({PAID: WORK}, now=now, days=bad, **known)


def test_the_periods_to_come_are_each_kept_whole():
    bound = sp.RailBound(first=WORK, last=WORK + 2, per_period_rao=10, window_from=WORK - 5, basis=sp.BASIS_RECENT)
    assert sp.bound_left({PAID: bound}) == {PAID: {
        "window_from_period": WORK - 5, "ahead_first_period": WORK, "ahead_last_period": WORK + 2,
        "ahead_periods": 3, "ahead_per_period_rao": 10, "ahead_basis": sp.BASIS_RECENT, "ahead_rao": 30,
        "ended": False}}
    assert sp.bound_left({PAID: NO_PERIODS})[PAID]["ahead_rao"] == 0


# -- an ended order ---------------------------------------------------------------------------------------------------


def test_an_ended_order_is_known_by_its_last_audited_period_and_released_after_the_audit_days():
    settled = [(PAID, WORK), (PAID, WORK + 4), (PAID, WORK - 3), ("order-b", WORK + 9), ("order-c", WORK + 1),
               ("order-d", WORK - 2)]
    rails = {PAID: WORK, "order-b": WORK, "order-d": WORK}
    end = cp.period_end(WORK + 4)
    closed = sp.closed_rails(rails, ended=[PAID, "order-d", "order-z"], settled=settled, now=end + 7 * 86_400 - 1)
    # Its last audited period (an archive before its rail's first counts for nothing), or the period before its
    # first with none. An open order (order-b) and a task not on the rail (order-z) are not there.
    assert closed == {PAID: sp.Closed(last=WORK + 4, released=False),
                      "order-d": sp.Closed(last=WORK - 1, released=True)}
    # Released once the audit days have passed since the end of that period, not a second before.
    assert sp.closed_rails(rails, ended=[PAID], settled=settled, now=end + 7 * 86_400)[PAID].released
    assert sp.closed_rails(rails, ended=[PAID], settled=settled, now=end + 86_400, days=1.0)[PAID].released
    assert not sp.closed_rails(rails, ended=[PAID], settled=settled, now=end + 86_399, days=1.0)[PAID].released
    for bad in (-1, float("nan"), float("inf"), True):
        with pytest.raises(po.PayoutError):
            sp.closed_rails(rails, ended=[PAID], settled=settled, now=end, days=bad)


def test_an_ended_order_keeps_no_period_to_come_and_its_work_awaiting_audit_until_it_is_released():
    now = cp.period_end(WORK + 4) + 86_400
    known = {"period_ceilings": {PAID: 0.05, "order-b": 0.05}, "rates": {PAID: 100.0, "order-b": 100.0}}
    per = ob.amount_rao(0.05, 100.0) + 1
    rails = {PAID: WORK, "order-b": WORK}
    ended = {PAID: sp.Closed(last=WORK + 4, released=False)}
    after = cp.period_of(now) + 1
    for closed in (ended, {PAID: sp.Closed(last=WORK + 4, released=True)}):
        bounds, _ = sp.rail_bounds(rails, now=now, closed=closed, **known)
        assert bounds[PAID] == sp.RailBound(first=after, last=after - 1, per_period_rao=per, ended=True,
                                            window_from=WORK)
        assert sp.bound_left(bounds)[PAID]["ahead_rao"] == 0
        # An open order keeps its periods to come, up to two days ahead.
        assert bounds["order-b"] == sp.RailBound(first=after, last=cp.period_of(now + 2 * 86_400),
                                                 per_period_rao=per, window_from=WORK)
    # Its work awaiting audit: counted as for an open order until it is released, then nothing.
    open_ones, _ = sp.unsettled_by_task(rails, [(PAID, WORK)], now=now, **known)
    assert open_ones[PAID] > 0 and open_ones["order-b"] > 0
    assert sp.unsettled_by_task(rails, [(PAID, WORK)], now=now, closed=ended, **known)[0] == open_ones
    released = {PAID: sp.Closed(last=WORK + 4, released=True)}
    held, _ = sp.unsettled_by_task(rails, [(PAID, WORK)], now=now, closed=released, **known)
    assert held == {"order-b": open_ones["order-b"]}
    assert sp.unsettled_rao(rails, [(PAID, WORK)], now=now, closed=released, **known)[0] == open_ones["order-b"]


def test_the_registry_view_names_the_orders_that_ended():
    from reliquary.ledger import sources

    period = {"settlement": cp.SETTLEMENT_PERIOD_EMA}
    entries = {
        "open": SimpleNamespace(params={**period, "cap": 0.05}, status="active"),
        "drained": SimpleNamespace(params={**period, "cap": 0.0, cp.TAIL_CAP_PARAM: 0.05}, status="active"),
        "zero": SimpleNamespace(params={**period, "cap": 0}, status="active"),
        "retired": SimpleNamespace(params={**period, "cap": 0.05}, status="retired", job_id="job-retired"),
        "retired-zero": SimpleNamespace(params={**period, "cap": 0.0}, status="retired"),
        "no-cap": SimpleNamespace(params=dict(period), status="active"),
        "odd-cap": SimpleNamespace(params={**period, "cap": "0"}, status="active"),
        "flag-cap": SimpleNamespace(params={**period, "cap": False}, status="active"),
        "not-a-period-task": SimpleNamespace(params={"cap": 0.0}, status="active"),
    }
    view = sources.registry_ceilings(entries)
    assert view.ended_tasks == ("drained", "retired", "retired-zero", "zero")
    assert view.retired_tasks == ("retired", "retired-zero")
    # Every retired task, whatever its cap now, and the job it names: the validator drains that job at the cap
    # the task held when it was retired.
    assert view.retired_jobs == {"retired": "job-retired", "retired-zero": None}


def test_a_job_reads_drained_only_when_its_public_status_says_so():
    from reliquary.ledger import sources

    asked = []

    def answer(state):
        def fetch(url):
            asked.append(url)
            if isinstance(state, Exception):
                raise state
            return state
        return fetch

    assert sources.job_drained("https://api.test/", "job a/1", fetch=answer({"state": "drained"})) == (
        True, "state 'drained'")
    assert asked == ["https://api.test/corpus/jobs/job%20a%2F1/status"]
    assert sources.job_drained("https://api.test", "j", fetch=answer({"state": "retired"})) == (
        False, "state 'retired'")
    assert sources.job_drained("https://api.test", "j", fetch=answer({})) == (False, "state None")
    assert sources.job_drained("https://api.test", "j", fetch=answer(None)) == (False, "no status")
    assert sources.job_drained("https://api.test", "j", fetch=answer(["drained"])) == (False, "no status")
    drained, why = sources.job_drained("https://api.test", "j", fetch=answer(TimeoutError("slow")))
    assert not drained and why == "status unreadable: TimeoutError: slow"
    asked.clear()
    assert sources.job_drained("https://api.test", None, fetch=answer({"state": "drained"})) == (
        False, "no job named in the registry")
    assert asked == []


def test_a_retired_order_whose_job_has_not_drained_is_never_released():
    rails, settled = {PAID: WORK, "order-b": WORK}, [(PAID, WORK), ("order-b", WORK)]
    long_after = cp.period_end(WORK) + 30 * 86_400
    closed = sp.closed_rails(rails, ended=[PAID, "order-b"], settled=settled, now=long_after, undrained=[PAID])
    assert closed == {PAID: sp.Closed(last=WORK, released=False), "order-b": sp.Closed(last=WORK, released=True)}
    # Drained, it is released once the audit days have passed since its last audited period, not before.
    assert not sp.closed_rails(rails, ended=[PAID], settled=settled, now=cp.period_end(WORK) + 86_399,
                               days=1.0)[PAID].released


def test_a_period_the_validator_settles_after_a_cap_0_it_has_not_read_yet_is_kept(journal):
    # The registry caps the order at 0 (not retired) once WORK + 4 is audited. The validator reads the 0 at its
    # next refresh, minutes later: in between it settles WORK + 5 at the cap it still holds.
    rails, known = {PAID: WORK}, {"period_ceilings": {PAID: 0.05}, "rates": {PAID: 147.6}}
    before, capped_at = [(PAID, WORK), (PAID, WORK + 4)], cp.period_end(WORK + 5) + 60
    closed = sp.closed_rails(rails, ended=[PAID], settled=before, now=capped_at)
    assert closed == {PAID: sp.Closed(last=WORK + 4, released=False)}
    # Before its archive, WORK + 5 awaits audit: kept at its period ceiling.
    waiting, _ = sp.unsettled_by_task(rails, before, now=capped_at, closed=closed, **known)
    audited, _ = sp.unsettled_by_task(rails, [*before, (PAID, WORK + 5)], now=capped_at, closed=closed, **known)
    assert waiting[PAID] - audited[PAID] == ob.amount_rao(0.05, 147.6)
    # Its archive lands ten minutes after the period's end: its pay is owed in detail, and it is the last audited
    # period, which the order is released a week after, not before.
    late = _ledger({PAID: {"5A": 0.01}}, work=WORK + 5)
    after = [*before, (PAID, WORK + 5)]
    closed = sp.closed_rails(rails, ended=[PAID], settled=after, now=late[0].earned_at)
    assert closed == {PAID: sp.Closed(last=WORK + 5, released=False)}
    assert sp.owed_by_task(late, journal, rails, late[0].earned_at) == {PAID: late[0].amount_rao}
    week = cp.period_end(WORK + 5) + 7 * 86_400
    assert not sp.closed_rails(rails, ended=[PAID], settled=after, now=week - 1)[PAID].released
    assert sp.closed_rails(rails, ended=[PAID], settled=after, now=week)[PAID].released


def test_a_tasks_three_terms_are_added(journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    owed = obligations[0].amount_rao
    # Ten periods to come at 1 alpha each, and 2 alpha awaiting audit.
    bounds = {PAID: sp.RailBound(first=WORK + 1, last=WORK + 10, per_period_rao=ALPHA, window_from=WORK)}
    kept = owed + 2 * ALPHA + 10 * ALPHA
    chain = FakeChain(stake_rao=kept + 3 * ALPHA, owners=OWNERS)
    receipt = _burn(journal, chain, obligations=obligations, cap=100 * ALPHA, execute=False, bounds=bounds,
                    unsettled={PAID: 2 * ALPHA})
    assert receipt["kept_by_task"] == {PAID: {
        "window_from_period": WORK, "ahead_first_period": WORK + 1, "ahead_last_period": WORK + 10,
        "ahead_periods": 10, "ahead_per_period_rao": ALPHA, "ahead_basis": sp.BASIS_CEILING,
        "ahead_rao": 10 * ALPHA, "ended": False, "owed_rao": owed, "owed_before_window_rao": 0,
        "unsettled_rao": 2 * ALPHA, "window_owed_rao": owed, "window_rao": owed + 2 * ALPHA, "kept_rao": kept}}
    assert (receipt["owed_rao"], receipt["unsettled_rao"], receipt["ahead_rao"]) == (owed, 2 * ALPHA, 10 * ALPHA)
    assert receipt["kept_rao"] == kept and receipt["surplus_rao"] == 3 * ALPHA == receipt["planned_rao"]
    # What is owed for periods before the window is its own term; the sum is the same.
    later = {PAID: replace(bounds[PAID], window_from=WORK + 1)}
    split = _burn(journal, chain, obligations=obligations, cap=100 * ALPHA, execute=False, bounds=later,
                  unsettled={PAID: 2 * ALPHA})["kept_by_task"][PAID]
    assert (split["owed_before_window_rao"], split["window_owed_rao"], split["window_rao"]) == (owed, 0, 2 * ALPHA)
    assert split["kept_rao"] == kept
    # Executed: the collector is left with what is kept.
    burned = _burn(journal, chain, obligations=obligations, cap=100 * ALPHA, bounds=bounds,
                   unsettled={PAID: 2 * ALPHA})
    assert burned["burned"]["rao"] == 3 * ALPHA and chain.stake == kept


def test_no_task_covers_for_another(journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    owed = obligations[0].amount_rao
    bounds = {PAID: sp.RailBound(first=WORK, last=WORK, per_period_rao=1),
              "order-b": sp.RailBound(first=WORK, last=WORK + 3, per_period_rao=ALPHA)}
    chain = FakeChain(stake_rao=owed + 6 * ALPHA, owners=OWNERS)
    receipt = _burn(journal, chain, obligations=obligations, cap=100 * ALPHA, execute=False,
                    collector=(PAID, "order-b"), bounds=bounds)
    by_task = receipt["kept_by_task"]
    assert (by_task[PAID]["kept_rao"], by_task["order-b"]["kept_rao"]) == (owed + 1, 4 * ALPHA)
    assert receipt["ahead_rao"] == 4 * ALPHA + 1 and receipt["kept_rao"] == owed + 4 * ALPHA + 1
    assert receipt["surplus_rao"] == 2 * ALPHA - 1


def test_a_paid_obligation_leaves_what_is_kept_and_the_stake_alike(journal):
    obligations = _ledger({PAID: {"5A": 0.01, "5B": 0.02}})
    paid = sum(o.amount_rao for o in obligations)
    bounds = {PAID: sp.RailBound(first=WORK + 1, last=WORK + 2, per_period_rao=ALPHA)}
    chain = FakeChain(stake_rao=50 * ALPHA, owners=OWNERS)
    before = _burn(journal, chain, obligations=obligations, cap=100 * ALPHA, execute=False, bounds=bounds)
    assert before["kept_by_task"][PAID]["owed_rao"] == paid and before["kept_rao"] == paid + 2 * ALPHA
    _pass(obligations, journal, chain)
    after = _burn(journal, chain, obligations=obligations, cap=100 * ALPHA, execute=False, bounds=bounds)
    assert after["kept_by_task"][PAID]["owed_rao"] == 0 and after["kept_rao"] == 2 * ALPHA
    # The stake fell by what was paid, and what is kept with it: the surplus is what it was.
    assert after["surplus_rao"] == before["surplus_rao"] == 50 * ALPHA - paid - 2 * ALPHA


def test_an_ended_order_paid_in_full_keeps_nothing(journal):
    # Its one work period was paid, and it works no more periods. A late part of that period is not kept for:
    # it would be paid from what the collector holds when it comes.
    obligations = _ledger({PAID: {"5A": 0.01, "5B": 0.02}})
    paid = sum(o.amount_rao for o in obligations)
    bounds = {PAID: sp.RailBound(first=WORK + 1, last=WORK, per_period_rao=paid, ended=True, window_from=WORK)}
    chain = FakeChain(stake_rao=paid + 3 * ALPHA, owners=OWNERS)
    _pass(obligations, journal, chain)
    receipt = _burn(journal, chain, obligations=obligations, cap=100 * ALPHA, execute=False, bounds=bounds)
    assert receipt["kept_by_task"] == {PAID: {
        "window_from_period": WORK, "ahead_first_period": WORK + 1, "ahead_last_period": WORK, "ahead_periods": 0,
        "ahead_per_period_rao": paid, "ahead_basis": sp.BASIS_CEILING, "ahead_rao": 0, "ended": True,
        "owed_rao": 0, "owed_before_window_rao": 0, "unsettled_rao": 0, "window_owed_rao": 0, "window_rao": 0,
        "kept_rao": 0}}
    assert receipt["kept_rao"] == 0 and receipt["surplus_rao"] == 3 * ALPHA == chain.stake


def test_a_rail_task_nothing_bounds_stops_the_burn(journal):
    chain = FakeChain(stake_rao=20 * ALPHA, owners=OWNERS)
    receipt = _burn(journal, chain, bounds={}, confirm=5 * ALPHA)
    assert f"nothing bounds what collector-rail task {PAID} may still be owed" in receipt["stopped"]
    assert receipt["surplus_rao"] == 0 and chain.submitted == [] and journal.batches() == []
    # A caller that says nothing of the registry burns nothing either.
    silent = asyncio.run(sp.run_burn((), journal=journal, chain=chain, config=_config(), collector_tasks=(),
                                     now=NOW, cap_rao=5 * ALPHA))
    assert "the registry was not read" in silent["stopped"] and silent["planned_rao"] == 0


def test_work_awaiting_audit_is_kept_on_top_of_the_periods_to_come_named_for_its_task_or_not():
    chain = FakeChain(stake_rao=20 * ALPHA, owners=OWNERS)
    snapshot = po.Journal(":memory:", read_only=True)
    bounds = {PAID: sp.RailBound(first=WORK, last=WORK + 1, per_period_rao=ALPHA)}
    apart = _burn(snapshot, chain, execute=False, cap=100 * ALPHA, unsettled=3 * ALPHA, bounds=bounds)
    assert apart["kept_rao"] == 5 * ALPHA and apart["unsettled_rao"] == 3 * ALPHA
    named = _burn(snapshot, chain, execute=False, cap=100 * ALPHA, unsettled={PAID: 3 * ALPHA}, bounds=bounds)
    assert named["kept_rao"] == 5 * ALPHA and named["unsettled_rao"] == 3 * ALPHA
    assert named["kept_by_task"][PAID]["window_rao"] == 3 * ALPHA


def test_a_payout_in_flight_holds_the_burn_and_a_burn_in_flight_holds_the_payer(journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = FakeChain(stake_rao=50 * ALPHA, owners=OWNERS, on_submit="drop")
    _pass(obligations, journal, chain, wait_seconds=1.0)
    held = _burn(journal, chain)
    assert held["stopped"] and "may still land" in held["stopped"] and held["in_flight_rao"] == obligations[0].amount_rao
    assert len(chain.submitted) == 1
    chain.head += 200
    chain.on_submit = "drop"
    burned_later = _burn(journal, chain, wait_seconds=1.0)      # the payout expires; the burn itself is dropped
    assert burned_later["recovered"][0]["state"] == po.BATCH_EXPIRED and burned_later["stopped"]
    blocked = _pass(obligations, journal, chain)
    assert blocked["stopped"] and "may still land" in blocked["stopped"]
    assert [b["kind"] for b in blocked["recovered"]] == [po.KIND_BURN]


def test_a_dropped_burn_expires_and_the_next_pass_burns_again_once(journal):
    chain = FakeChain(stake_rao=20 * ALPHA, owners=OWNERS, on_submit="drop")
    _burn(journal, chain, wait_seconds=1.0)
    chain.head += 200
    chain.on_submit = "include"
    preview = _burn(journal, chain, execute=False)
    assert preview["burned_today_rao"] == 0 and preview["planned_rao"] == 5 * ALPHA   # the expired one frees the cap
    again = _burn(journal, chain)
    assert [b["state"] for b in again["recovered"]] == [po.BATCH_EXPIRED]
    assert again["burned"]["rao"] == 5 * ALPHA and chain.stake == 15 * ALPHA


def test_a_burn_whose_event_is_missing_counts_nothing_and_stops_for_a_person(journal):
    chain = FakeChain(stake_rao=20 * ALPHA, owners=OWNERS, on_submit="drop")
    _burn(journal, chain, wait_seconds=1.0)
    (signed,) = chain.submitted
    chain.land(signed, events=[{"module": "System", "event": "ExtrinsicSuccess", "attributes": {}}])
    receipt = _burn(journal, chain)
    assert receipt["recovered"][0]["state"] == po.BATCH_MISMATCH and receipt["stopped"]
    assert receipt["burned"]["rao"] == 0
    assert receipt["landed_not_as_planned"] == [receipt["recovered"][0]["batch_id"]]
    assert len(chain.submitted) == 1
    assert receipt["burned_today_rao"] == 5 * ALPHA       # it may have burned: it still counts against the cap


def test_a_burn_receipt_totals_the_payouts_it_settles(journal):
    obligations = _ledger({PAID: {"5A": 0.01}})
    chain = FakeChain(stake_rao=50 * ALPHA, owners=OWNERS, on_submit="drop")
    _pass(obligations, journal, chain, wait_seconds=1.0)
    (signed,) = chain.submitted
    chain.land(signed)                                    # the payout lands; a burn run settles it
    chain.on_submit = "include"
    receipt = _burn(journal, chain, obligations=obligations)
    assert receipt["recovered"][0]["kind"] == po.KIND_TRANSFERS and receipt["paid"]["transfers"] == 1
    assert receipt["paid"]["rao"] == obligations[0].amount_rao and receipt["burned"]["rao"] == 5 * ALPHA


def test_a_failed_last_stake_read_still_leaves_a_receipt(journal):
    chain = FakeChain(stake_rao=20 * ALPHA, owners=OWNERS)
    reads = {"n": 0}
    original = chain.collector_stake_rao

    async def flaky(block):
        reads["n"] += 1
        if reads["n"] > 2:                                # the dry run's and the execution's first reads work
            raise po.ChainReadError("read timed out")
        return await original(block)

    chain.collector_stake_rao = flaky
    receipt = _burn(journal, chain)
    assert receipt["burned"]["rao"] == 5 * ALPHA and receipt["collector_stake_after_rao"] is None


def test_a_collector_held_by_the_subnet_owner_burns_nothing(journal):
    chain = FakeChain(stake_rao=20 * ALPHA, owners=OWNERS)
    chain.subnet = (COLLECTOR, "5OwnerHot")
    receipt = _burn(journal, chain, confirm=5 * ALPHA)
    assert "subnet owner's" in receipt["stopped"] and chain.submitted == []


def test_an_extrinsic_signed_outside_stops_the_burn(journal):
    chain = FakeChain(stake_rao=20 * ALPHA, owners=OWNERS)
    chain.foreign()
    receipt = _burn(journal, chain, confirm=5 * ALPHA)
    assert "expects 0" in receipt["stopped"] and chain.submitted == []


def test_no_cap_burns_nothing(journal):
    chain = FakeChain(stake_rao=20 * ALPHA, owners=OWNERS)
    receipt = _burn(journal, chain, cap=0)
    assert receipt["planned_rao"] == 0 and chain.submitted == [] and receipt["stopped"] is None


def test_burning_needs_the_collectors_signer_and_a_whole_cap(journal):
    chain = FakeChain(stake_rao=20 * ALPHA, owners=OWNERS)
    with pytest.raises(po.PayoutError):
        asyncio.run(sp.run_burn((), journal=journal, chain=chain, config=_config(), collector_tasks=(),
                                now=NOW, cap_rao=ALPHA, cannot_know=(), execute=True, signer=None, clock=lambda: NOW))
    with pytest.raises(po.PayoutError):
        asyncio.run(sp.run_burn((), journal=journal, chain=chain, config=_config(), collector_tasks=(),
                                now=NOW, cap_rao=1.5, execute=False))


def test_a_burn_event_must_be_the_collectors_on_its_subnet_and_no_more_than_asked():
    batch = {"burn_rao": 10}

    def inclusion(*attributes):
        return po.Inclusion(block_number=1, block_hash="0x1", success=True, events=(
            {"module": "SubtensorModule", "event": "AlphaBurned", "attributes": list(attributes)},))

    ok, _ = po.reconcile_burn(batch, inclusion(COLLECTOR, COLLECTOR_HOT, 10, 81), collector_coldkey=COLLECTOR,
                              collector_hotkey=COLLECTOR_HOT, netuid=81)
    assert ok
    for attributes in ((COLLECTOR, COLLECTOR_HOT, 11, 81), ("5Other", COLLECTOR_HOT, 10, 81),
                       (COLLECTOR, COLLECTOR_HOT, 10, 3)):
        bad, _ = po.reconcile_burn(batch, inclusion(*attributes), collector_coldkey=COLLECTOR,
                                   collector_hotkey=COLLECTOR_HOT, netuid=81)
        assert not bad


def test_burn_receipts_are_published_beside_payouts(tmp_path, monkeypatch, journal):
    from reliquary.ledger import receipts as rc
    from tests.unit.test_ledger_payout import _published

    chain = FakeChain(stake_rao=20 * ALPHA, owners=OWNERS)
    path = po.write_receipt(_burn(journal, chain), tmp_path / "receipts", prefix="burn")
    bucket = _published(monkeypatch)
    done = asyncio.run(rc.publish([path], execute=True))
    assert done[0]["key"] == f"reliquary/public/payouts/burns/2026-11-28/{path.name}"
    entry = json.loads(bucket.objects[rc.INDEX_KEY][0])["receipts"][0]
    assert entry["kind"] == "burns" and entry["burned_rao"] == 5 * ALPHA and len(entry["paid_batches"]) == 1


def test_a_journal_from_before_burns_is_migrated_at_once_and_read_only_dry_runs_work(tmp_path):
    import sqlite3

    path = tmp_path / "old.sqlite"
    db = sqlite3.connect(path)
    db.executescript(po._TABLES)          # the tables as first released: no receipted, kind or burn_rao column
    db.execute("INSERT INTO payout_batches(batch_id, pass_day, state, transfers, created_at, updated_at) "
               "VALUES('old', '2026-11-28', 'finalized', '[]', 1, 1)")
    db.commit()
    db.close()
    snapshot = po.Journal(path, read_only=True)              # a dry run's view: migrated in memory only
    assert snapshot.batch("old")["kind"] == po.KIND_TRANSFERS and snapshot.burned_on(date(2026, 11, 28)) == 0
    snapshot.close()
    assert "kind" not in {row[1] for row in sqlite3.connect(path).execute("PRAGMA table_info(payout_batches)")}
    journal = po.Journal(path)
    journal.reserve_burn("b", date(2026, 11, 28), 7)
    assert journal.batch("b")["kind"] == po.KIND_BURN and journal.in_flight_rao() == 7
    journal.close()


# -- the collector's status ------------------------------------------------------------------------------------------


class _Chain:
    def __init__(self, *, owner_hotkey="5Owner"):
        self.owner_hotkey = owner_hotkey

    async def get_current_block(self):
        return 9_600_000

    async def query_subtensor(self, name, params=None, block=None):
        return SimpleNamespace(value={"bits": int(0.866 * 2**32)} if name == "MinerBurned" else True)

    async def get_metagraph_info(self, netuid, selected_indices=None, block=None):
        return SimpleNamespace(hotkeys=["5Owner", COLLECTOR_HOT], coldkeys=["ck-owner", COLLECTOR],
                               incentives=[0.9, 0.0087], emission=[130.0, 1.28], owner_hotkey=self.owner_hotkey,
                               owner_coldkey="ck-owner", last_step=9_599_990, tempo=360, immunity_period=4096,
                               commit_reveal_weights_enabled=True, commit_reveal_period=1,
                               block_at_registration=[1, 9_590_000])

    async def get_stake(self, coldkey, hotkey, netuid, block=None):
        return SimpleNamespace(rao=12 * ALPHA)


def test_the_collector_status_reads_miner_burned_the_collector_and_the_owner_hotkey():
    from reliquary.ledger.sources import read_collector_status

    status = asyncio.run(read_collector_status(_Chain(), 81, collector_hotkey=COLLECTOR_HOT,
                                               collector_coldkey=COLLECTOR))
    assert status["miner_burned"] == pytest.approx(0.866, abs=1e-9) and status["transfer_toggle"] is True
    assert (status["uid"], status["coldkey"], status["held_by_owner"]) == (1, COLLECTOR, None)
    assert status["stake_rao"] == 12 * ALPHA and status["emission_alpha"] == 1.28
    assert (status["commit_reveal"], status["commit_reveal_period"], status["registered_at"]) == (True, 1, 9_590_000)
    missing = asyncio.run(read_collector_status(_Chain(), 81, collector_hotkey="5Nobody"))
    assert missing["uid"] is None and missing["stake_rao"] is None
    owners = asyncio.run(read_collector_status(_Chain(owner_hotkey=COLLECTOR_HOT), 81, collector_hotkey=COLLECTOR_HOT))
    assert owners["held_by_owner"] == ["it is the subnet owner hotkey"]


def test_the_tier_check_scales_from_the_previous_tier_and_reads_the_collectors_share():
    from reliquary.ledger.sources import tier_check

    unpaid = 0.945
    # From 0 to 1 %: before x 0.99.
    assert tier_check(unpaid, 0.01, unpaid * 0.99)["within"]
    # From 1 % to 10 %, a correct release: before x 0.90 / 0.99 (not before x 0.90).
    before = unpaid * 0.99
    assert tier_check(before, 0.10, unpaid * 0.90, from_fraction=0.01)["within"]
    assert not tier_check(before, 0.10, unpaid * 0.90)["within"]
    assert tier_check(unpaid * 0.90, 0.50, unpaid * 0.50, from_fraction=0.10)["within"]
    # The drift-free check: the collector's part of what is unpaid is the fraction, whatever demand did.
    drifted = 0.80
    check = tier_check(unpaid, 0.01, drifted * 0.99, collector_incentive=drifted * 0.01)
    assert not check["within"] and check["collector_share_within"] and check["landed"]
    assert not tier_check(unpaid, 0.01, unpaid, collector_incentive=0.0)["landed"]
    for bad in ({"before": 86.6}, {"fraction": 1.5}, {"from_fraction": 1.0}):
        with pytest.raises(ValueError):
            tier_check(**{"before": 0.9, "fraction": 0.5, "now": 0.45, **bad})


# -- the CLI ----------------------------------------------------------------------------------------------------------


def _quiet_chain(monkeypatch, chain):
    from reliquary.ledger import cli

    class _Subtensor(_Chain):
        async def close(self):
            return None

    async def fake_subtensor(network):
        return _Subtensor()

    async def none_published(*, strict, **_):
        return 0

    monkeypatch.setattr(cli, "_subtensor", fake_subtensor)
    monkeypatch.setattr(cli, "_payout_chain", lambda subtensor, **kwargs: chain)
    monkeypatch.setattr(cli, "_published_transfers", none_published)
    return cli


def test_burn_surplus_is_a_dry_run_by_default_and_execution_inputs_are_pinned(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    chain = FakeChain(stake_rao=20 * ALPHA, owners=OWNERS)
    cli = _quiet_chain(monkeypatch, chain)
    base = ["burn-surplus", "--collector-coldkey", COLLECTOR, "--collector-hotkey", COLLECTOR_HOT]
    result = CliRunner().invoke(cli.ledger_app, base + ["--cap", "4", "--prices", "none",
                                                        "--as-of", "2026-11-28T13:00:00"])
    assert result.exit_code == 3, result.output            # no journal yet: an execution would stop
    assert "DRY-RUN surplus burn" in result.output and "this pass burns 0.000000000 alpha" in result.output
    assert chain.submitted == [] and not (tmp_path / "home/.reliquary/payout/journal.sqlite").exists()
    assert list((tmp_path / "home/.reliquary/payout/receipts").glob("burn-2026-11-28-dry-run-*.json"))
    wallet = ["--execute", "--cap", "1", "--wallet-name", "w"]
    for args in (["--execute", "--wallet-name", "w"], wallet + ["--prices", "none"],
                 ["--confirm-rao", "5", "--cap", "1"], wallet + ["--as-of", "2026-11-27T13:00:00"],
                 wallet + ["--archives", str(tmp_path)], wallet + ["--assume-collector", PAID],
                 ["--rate", "chain"], ["--history-days", "30"]):
        refused = CliRunner().invoke(cli.ledger_app, base + args)
        assert refused.exit_code != 0, args


def _archives(tmp_path, docs):
    folder = tmp_path / "archives"
    for task, work, body in docs:
        (folder / task).mkdir(parents=True, exist_ok=True)
        (folder / task / f"{work:010d}-{work + 1:010d}.json").write_text(json.dumps(body))
    return folder


def _view(monkeypatch, *, present=True, rails=None, ceilings=None, period_ceilings=None, ended=()):
    from reliquary.ledger import sources

    async def read(**_):
        caps = {task: 0.05 for task in (rails or {})}
        return sources.RegistryView(ceilings=ceilings or {}, pay_ceilings=caps,
                                    floored=[], collector_tasks=sorted(rails or {}),
                                    collector_from=dict(rails or {}), present=present,
                                    period_ceilings=caps if period_ceilings is None else period_ceilings,
                                    ended_tasks=tuple(ended))

    monkeypatch.setattr(sources, "read_registry_ceilings", read)


def _collect(tmp_path, journal_path, archives, **kwargs):
    from reliquary.ledger import cli

    return asyncio.run(cli.collect_burn(
        now=NOW, archives=str(archives), network="test", netuid=81, collector_coldkey=COLLECTOR,
        collector_hotkey=COLLECTOR_HOT, journal_path=journal_path, receipts=tmp_path / "r", cap_rao=5 * ALPHA,
        reserve_rao=0, era_period=64, assume_collector=[], execute=False, confirm_rao=None, wallet_name=None,
        wallet_path=None, wait_seconds=1.0, **{"prices": "registry", **kwargs}))


def test_collect_burn_fails_closed_when_what_is_owed_cannot_be_known(tmp_path, monkeypatch, journal):
    chain = FakeChain(stake_rao=20 * ALPHA, owners=OWNERS)
    _quiet_chain(monkeypatch, chain)
    body = {"task_id": PAID, "job_id": PAID, "work_period": WORK, "rewards_by_hotkey": {"5A": 0.01}, "cap": 0.5,
            "budget": 0.5, "max_price_per_token": 1e-8, "settled_at": cp.period_end(WORK) + 600}
    archives = _archives(tmp_path, [(PAID, WORK, body)])
    priced = {PAID: [ob.Ceiling(miner_alpha_per_period=147.6, max_price_pool_share_per_token=1e-8)]}
    journal.close()
    # The registry object is absent: no task reads as on the rail, and nothing may be burned.
    _view(monkeypatch, present=False)
    receipt, _ = _collect(tmp_path, journal.path, archives)
    assert "registry is not in the bucket" in receipt["stopped"]
    # An archive of a collector-rail task priced under no known ceiling: what it owes is unknown.
    _view(monkeypatch, rails={PAID: 0})
    receipt, _ = _collect(tmp_path, journal.path, archives)
    assert "could not be valued" in receipt["stopped"]
    # A priced part establishes an obligation. With no archive in the window (here the clock's period alone)
    # to read the task's recent pay from, its periods to come are kept at the ceiling: far more than the
    # collector holds.
    _view(monkeypatch, rails={PAID: 0}, ceilings=priced)
    receipt, _ = _collect(tmp_path, journal.path, archives, unsettled_days=0.0)
    assert receipt["stopped"] is None and receipt["planned_rao"] == 0 == receipt["surplus_rao"]
    assert receipt["owed_rao"] == ob.amount_rao(0.01, 147.6)
    assert receipt["unsettled_rao"] == ob.amount_rao(0.05, 147.6)            # the clock's period, at the ceiling
    assert receipt["ahead_rao"] == 40 * (ob.amount_rao(0.05, 147.6) + 1) > 20 * ALPHA
    assert receipt["kept_rao"] == receipt["owed_rao"] + receipt["unsettled_rao"] + receipt["ahead_rao"]
    assert receipt["kept_by_task"][PAID]["ahead_basis"] == sp.BASIS_CEILING
    # A collector-rail task with no period ceiling (no cap, or a requested cap that does not read): nothing
    # bounds its work awaiting audit, nor its periods to come.
    _view(monkeypatch, rails={PAID: 0}, ceilings=priced, period_ceilings={})
    receipt, _ = _collect(tmp_path, journal.path, archives, unsettled_days=0.0)
    assert f"collector-rail task {PAID} has no cap or no frozen rate" in receipt["stopped"]
    assert receipt["planned_rao"] == 0
    # The registry was not read at all.
    receipt, _ = _collect(tmp_path, journal.path, archives, prices="none")
    assert "the registry was not read" in receipt["stopped"] and receipt["planned_rao"] == 0
    # A task the journal paid that the registry no longer puts on the rail.
    handle = po.Journal(journal.path)
    obligations = _ledger({PAID: {"5A": 0.01}})
    transfers, _, _ = po.plan_transfers([(o, "5ColdA") for o in obligations], available_rao=10**12,
                                        min_transfer_rao=0)
    handle.reserve("x", date(2026, 11, 28), transfers, {o.obligation_id: o for o in obligations},
                   {o.obligation_id: "5ColdA" for o in obligations})
    handle.close()
    _view(monkeypatch, rails={})
    receipt, _ = _collect(tmp_path, journal.path, archives)
    assert f"task {PAID} was paid by the collector" in receipt["stopped"]


@pytest.mark.parametrize("execute", [True, False])
@pytest.mark.parametrize("before, change", [
    ("native", None), ("native", "a rail"), ("native", "an old rail"), ("a rail", None), ("a rail", "a rail"),
    ("a rail", "a rail that takes it all"), ("a rail", "its first period"), ("a rail", "its ceiling"),
    ("a rail", "its cap"), ("a rail", "its rate"), ("a rail", "its order ending"), ("an ended rail", None),
    ("an ended rail", "its order reopening")])
def test_the_registry_is_read_again_after_the_finalized_balance(tmp_path, monkeypatch, journal, before, change,
                                                                execute):
    # A dry run reads it again too: with a payer, the amount it prints is the one the collector's coldkey signs.
    # What orders do all day is kept for (``test_ledger_burn_registry_moves``); what may change what past work is
    # owed stops the burn.
    stops = change in ("an old rail", "its first period", "its ceiling", "its rate")
    from typer.testing import CliRunner
    from reliquary.ledger import sources

    chain = FakeChain(stake_rao=20 * ALPHA, owners=OWNERS)
    cli = _quiet_chain(monkeypatch, chain)
    journal.close()
    observed = []
    read_balance = chain.collector_stake_rao

    async def balance(block):
        observed.append("balance")
        return await read_balance(block)

    class NoArchives:
        async def refs(self, **_):
            return []

        async def closings(self, tasks, **_):
            return sources.ClosingsRead(found={})

    def view(changed):
        # A ceiling so small that every period since the rail's first keeps far less than an alpha.
        rails, ceiling, rate = ({PAID: WORK} if before in ("a rail", "an ended rail") else {}), 1e-9, 100.0
        asked, recent = {}, cp.period_of(time.time())
        ended = (PAID,) if before == "an ended rail" else ()
        if changed == "its order ending":
            ended = (PAID,)
        elif changed == "its order reopening":
            ended = ()
        elif changed == "a rail":
            rails = {**rails, "order-b": recent}
        elif changed == "a rail that takes it all":
            rails, asked = {**rails, "order-b": recent}, {"order-b": 0.5}
        elif changed == "an old rail":
            rails = {**rails, "order-b": recent - 141}
        elif changed == "its first period":
            rails = {PAID: WORK - 1}
        elif changed == "its ceiling":
            ceiling = 2e-9
        elif changed == "its rate":
            rate = 101.0
        elif changed == "its cap":
            asked = {PAID: ceiling}
            ceiling /= 2
        caps = {task: ceiling for task in rails}
        priced = {task: [ob.Ceiling(miner_alpha_per_period=rate, max_price_pool_share_per_token=1e-8)]
                  for task in rails}
        return sources.RegistryView(ceilings=priced, pay_ceilings=caps, floored=[], collector_tasks=sorted(rails),
                                    collector_from=rails, present=True, period_ceilings={**caps, **asked},
                                    ended_tasks=ended)

    async def registry():
        found = view(change if "balance" in observed else None)
        observed.append("registry")
        return found

    monkeypatch.setattr(sources, "BucketArchives", NoArchives)
    monkeypatch.setattr(chain, "collector_stake_rao", balance)
    monkeypatch.setattr(sources, "read_registry_ceilings", registry)
    monkeypatch.setattr(cli, "_wallet_signer", lambda *a, **kw: FakeSigner())
    signing = ["--execute", "--wallet-name", "test", "--confirm-rao", str(5 * ALPHA)] if execute else []
    result = CliRunner().invoke(cli.ledger_app, [
        "burn-surplus", *signing, "--collector-coldkey", COLLECTOR, "--collector-hotkey", COLLECTOR_HOT,
        "--cap", "5", "--journal", str(journal.path), "--receipts", str(tmp_path / "receipts")])
    assert observed[:3] == ["registry", "balance", "registry"]
    receipt = json.loads(next((tmp_path / "receipts").glob("*.json")).read_text())
    if stops:
        assert result.exit_code == 3 and "changed in the registry while the balance was read" in result.output
        assert receipt["planned_rao"] == 0 and not chain.submitted
    elif change == "a rail that takes it all":
        # 41 periods at 50 alpha: nothing is left to burn, and the receipt names the order that took it.
        assert receipt["stopped"] is None and receipt["planned_rao"] == 0 and not chain.submitted
        assert receipt["kept_by_task"]["order-b"]["kept_rao"] == 41 * 50 * ALPHA + 40
    elif execute:
        assert result.exit_code == 0 and len(chain.submitted) == 1
        assert receipt["burned"]["rao"] == 5 * ALPHA
    else:
        assert result.exit_code == 0 and receipt["planned_rao"] == 5 * ALPHA and not chain.submitted


def test_collector_status_says_whether_a_tier_landed(monkeypatch):
    from typer.testing import CliRunner

    cli = _quiet_chain(monkeypatch, None)
    base = ["collector-status", "--collector-hotkey", COLLECTOR_HOT, "--collector-coldkey", COLLECTOR]
    result = CliRunner().invoke(cli.ledger_app, base + ["--before", "0.8747", "--fraction", "0.01"])
    assert result.exit_code == 0, result.output
    assert "MinerBurned 0.866000 (86.6000%)" in result.output and "UID 1" in result.output
    assert "AS EXPECTED" in result.output and "commit-reveal on, period 1" in result.output
    assert "immune until about block 9594096" in result.output
    for bad in (["--before", "0.9"], ["--before", "86.6", "--fraction", "0.01"],
                ["--before", "0.9", "--fraction", "1.5"], ["--before", "0.9", "--fraction", "0.1",
                                                           "--from-fraction", "1"]):
        assert CliRunner().invoke(cli.ledger_app, base + bad).exit_code != 0, bad


def test_a_burn_is_signed_with_an_era_begun_before_the_head(journal):
    chain, signer = FakeChain(stake_rao=20 * ALPHA, owners=OWNERS), FakeSigner()
    head = chain.head
    assert _burn(journal, chain, signer=signer)["burned"]["rao"] == 5 * ALPHA
    assert [s.era_block for s in signer.signed] == [head - po.BIRTH_LAG_BLOCKS]


def test_a_burn_the_nodes_pool_refuses_was_never_sent(journal):
    chain = FakeChain(stake_rao=20 * ALPHA, owners=OWNERS, on_submit="reject")
    receipt = _burn(journal, chain)
    assert receipt["batches"][0]["state"] == po.BATCH_EXPIRED and "nothing was burned" in receipt["stopped"]
    assert receipt["burned"]["rao"] == 0 and journal.burned_on(date(2026, 11, 28)) == 0   # the cap is not spent
    chain.on_submit = "include"
    assert _burn(journal, chain)["burned"]["rao"] == 5 * ALPHA and chain.stake == 15 * ALPHA


# -- with the payer of today: a proxy, with or without a delay ----------------------------------------------------------

def _payer_journal(tmp_path):
    handle = po.Journal(tmp_path / "payer.sqlite")
    handle.initialise(collector_coldkey=COLLECTOR, netuid=81, nonce=0, reason="a first journal", payer=PAYER)
    return handle


def _run(journal, chain, config, *, execute=False, signer=None, obligations=(), now=NOW, **kwargs):
    return asyncio.run(sp.run_burn(obligations, journal=journal, chain=chain, config=config, collector_tasks={},
                                   now=now, cap_rao=5 * ALPHA, cannot_know=(), execute=execute, signer=signer,
                                   clock=lambda: now, **kwargs))


def test_a_payers_journal_shows_the_surplus_and_never_burns(tmp_path):
    handle = _payer_journal(tmp_path)
    try:
        chain = ProxyChain(stake_rao=8 * ALPHA, owners=OWNERS)
        config = _config(payer=PAYER)
        receipt = _run(handle, chain, config)
        # The amount is computed against the payer's journal, for the collector's coldkey to sign.
        assert receipt["stopped"] is None and receipt["planned_rao"] == 5 * ALPHA and receipt["payer"] == PAYER
        for signer in (FakeProxySigner(), FakeSigner()):
            with pytest.raises(po.PayoutError, match="signed by the collector's coldkey"):
                _run(handle, chain, config, execute=True, signer=signer, confirm_rao=5 * ALPHA)
        # Nor from a configuration that names no payer on a journal that has one.
        with pytest.raises(po.PayoutError, match="signed by the collector's coldkey"):
            _run(handle, chain, _config(), execute=True, signer=FakeSigner(), confirm_rao=5 * ALPHA)
        assert chain.submitted == [] and handle.batches() == []
    finally:
        handle.close()


def test_a_signer_that_is_a_proxy_of_the_collector_does_not_burn(journal):
    chain = FakeChain(stake_rao=8 * ALPHA, owners=OWNERS)
    with pytest.raises(po.PayoutError, match="the collector's signer"):
        _run(journal, chain, _config(), execute=True, signer=FakeProxySigner(), confirm_rao=5 * ALPHA)
    assert chain.submitted == []


def test_an_announced_batch_stays_owed_until_it_is_paid(tmp_path):
    handle = _payer_journal(tmp_path)
    try:
        obligations = _ledger({PAID: {"5A": 0.01}})
        owed = obligations[0].amount_rao
        chain = DelayChain(stake_rao=owed + 3 * ALPHA, owners=OWNERS)
        _delay_pass(obligations, handle, chain)
        config = _config(payer=PAYER, payer_delay=DAY_BLOCKS)
        waiting = _run(handle, chain, config)
        # Announced, not paid: its stake is spoken for, and is no surplus.
        assert waiting["in_flight_rao"] == owed and waiting["surplus_rao"] == 3 * ALPHA
        chain.head += DAY_BLOCKS
        _delay_pass(obligations, handle, chain, signer=FakeDelaySigner())
        paid = _run(handle, chain, config)
        assert paid["in_flight_rao"] == 0 and paid["surplus_rao"] == 3 * ALPHA == chain.stake
    finally:
        handle.close()


def test_burn_surplus_with_a_payer_is_a_dry_run_only(tmp_path):
    from typer.testing import CliRunner

    from reliquary.ledger import cli

    args = ["burn-surplus", "--collector-coldkey", COLLECTOR, "--collector-hotkey", COLLECTOR_HOT, "--cap", "5",
            "--journal", str(tmp_path / "j.sqlite"), "--receipts", str(tmp_path / "r")]
    live = args + ["--execute", "--wallet-name", "collector", "--confirm-rao", "1"]
    assert CliRunner().invoke(cli.ledger_app, live + ["--payer", PAYER]).exit_code == 2
    for own in (COLLECTOR, COLLECTOR_HOT):
        assert CliRunner().invoke(cli.ledger_app, args + ["--payer", own]).exit_code == 2
    assert CliRunner().invoke(cli.ledger_app, args + ["--payer-delay", "7200"]).exit_code == 2


def test_a_burn_of_unreadable_outcome_stays_spoken_for_and_counts_against_the_cap(journal):
    chain = FakeChain(stake_rao=20 * ALPHA, owners=OWNERS, on_submit="drop")
    _burn(journal, chain, wait_seconds=1.0)
    (signed,) = chain.submitted
    chain.land(signed, events=[], outcome=None)     # included, its events unreadable: it may have burned
    receipt = _burn(journal, chain)
    assert receipt["recovered"][0]["state"] == po.BATCH_UNKNOWN and receipt["stopped"]
    assert journal.in_flight_rao() == 5 * ALPHA and receipt["burned_today_rao"] == 5 * ALPHA
    assert receipt["planned_rao"] == 0 and len(chain.submitted) == 1


def test_an_extrinsic_signed_between_the_check_and_the_burn_stops_it(journal):
    class Raced(FakeChain):
        reads = 0

        async def payer_nonce(self, block):
            self.reads += 1
            return self.nonce + (1 if self.reads >= 2 else 0)   # another extrinsic lands after the journal's check

    chain = Raced(stake_rao=20 * ALPHA, owners=OWNERS)
    receipt = _run(journal, chain, _config(), execute=True, signer=FakeSigner(), confirm_rao=5 * ALPHA)
    assert "another extrinsic was signed" in receipt["stopped"] and chain.submitted == [] and journal.batches() == []


def test_a_rail_keeps_its_three_terms_and_the_rest_is_burned(tmp_path, monkeypatch, journal):
    body = {"task_id": PAID, "job_id": PAID, "work_period": WORK, "rewards_by_hotkey": {"5A": 0.01}, "cap": 0.5,
            "budget": 0.5, "max_price_per_token": 1e-8, "settled_at": cp.period_end(WORK) + 600}
    archives = _archives(tmp_path, [(PAID, WORK, body)])
    priced = {PAID: [ob.Ceiling(miner_alpha_per_period=147.6, max_price_pool_share_per_token=1e-8)]}
    journal.close()
    _view(monkeypatch, rails={PAID: WORK}, ceilings=priced)
    owed, ceiling = ob.amount_rao(0.01, 147.6), ob.amount_rao(0.05, 147.6)
    current = cp.period_of(NOW)
    assert current == WORK + 40
    # The window (seven days) starts at the rail's first period. WORK is settled: it keeps its detail and no more,
    # so a late part of it is not kept for. The forty periods since have no archive: each awaits its audit at the
    # ceiling. The forty periods to come (two days) are each kept at the most one period of the window owed.
    unsettled, ahead = 40 * ceiling, 40 * owed
    kept = owed + unsettled + ahead
    cli = _quiet_chain(monkeypatch, FakeChain(stake_rao=kept + 3 * ALPHA, owners=OWNERS))
    receipt, _ = _collect(tmp_path, journal.path, archives)
    assert receipt["stopped"] is None and receipt["surplus_rao"] == 3 * ALPHA == receipt["planned_rao"]
    assert receipt["kept_by_task"][PAID] == {
        "window_from_period": WORK, "ahead_first_period": current + 1, "ahead_last_period": current + 40,
        "ahead_periods": 40, "ahead_per_period_rao": owed, "ahead_basis": sp.BASIS_RECENT, "ahead_rao": ahead,
        "ended": False, "owed_rao": owed, "owed_before_window_rao": 0, "unsettled_rao": unsettled,
        "window_owed_rao": owed, "window_rao": owed + unsettled, "kept_rao": kept}
    assert receipt["kept_rao"] == kept and receipt["ahead_rao"] == ahead
    assert receipt["sources"]["ahead_days"] == 2.0 and receipt["sources"]["unsettled_days"] == 7.0
    printed = cli.render_burn(receipt, capped=True)
    assert (f"{PAID}: keeps {kept / ALPHA:.9f} = owed before period {WORK} 0.000000000 + window "
            f"{(owed + unsettled) / ALPHA:.9f} (owed {owed / ALPHA:.9f} + awaiting audit {unsettled / ALPHA:.9f}) "
            f"+ to come {ahead / ALPHA:.9f} (40 x {owed / ALPHA:.9f} (recent), periods {current + 1} to "
            f"{current + 40})") in printed
    # No day ahead keeps no period to come.
    receipt, _ = _collect(tmp_path, journal.path, archives, ahead_days=0.0)
    assert receipt["kept_rao"] == kept - ahead and receipt["surplus_rao"] == 3 * ALPHA + ahead
    # A window of one day: WORK is before it, its detail kept as owed before the window. No archive in the
    # window: the periods to come at the ceiling. Twenty-one periods of the window await their audit.
    receipt, _ = _collect(tmp_path, journal.path, archives, unsettled_days=1.0)
    task = receipt["kept_by_task"][PAID]
    assert (task["window_from_period"], task["owed_before_window_rao"], task["window_owed_rao"]) == (WORK + 20, owed, 0)
    assert (task["unsettled_rao"], task["ahead_basis"], task["ahead_per_period_rao"]) == (
        21 * ceiling, sp.BASIS_CEILING, ceiling + 1)
    assert task["kept_rao"] == owed + 21 * ceiling + 40 * (ceiling + 1)
    assert "(ceiling)" in cli.render_burn(receipt, capped=True)
    # Work awaiting audit is kept at the period ceiling (the cap the order asked for, here above its sized cap):
    # the settler pays a period at the cap the task holds when it settles.
    _view(monkeypatch, rails={PAID: WORK}, ceilings=priced, period_ceilings={PAID: 0.25})
    receipt, _ = _collect(tmp_path, journal.path, archives)
    assert receipt["kept_by_task"][PAID]["unsettled_rao"] == 40 * ob.amount_rao(0.25, 147.6)
    assert receipt["kept_by_task"][PAID]["ahead_per_period_rao"] == owed
    _view(monkeypatch, rails={PAID: WORK}, ceilings=priced)

    # Transfers in the published receipts are what a rail the registry shows is expected to have paid.
    async def two_paid(*, strict, **_):
        return 2

    monkeypatch.setattr(cli, "_published_transfers", two_paid)
    receipt, _ = _collect(tmp_path, journal.path, archives)
    assert receipt["stopped"] is None and receipt["sources"]["published_transfers"] == 2


def test_an_ended_order_keeps_no_period_to_come_then_only_what_it_is_owed(tmp_path, monkeypatch, journal):
    body = {"task_id": PAID, "job_id": PAID, "work_period": WORK, "rewards_by_hotkey": {"5A": 0.01}, "cap": 0.5,
            "budget": 0.5, "max_price_per_token": 1e-8, "settled_at": cp.period_end(WORK) + 600}
    archives = _archives(tmp_path, [(PAID, WORK, body)])
    priced = {PAID: [ob.Ceiling(miner_alpha_per_period=147.6, max_price_pool_share_per_token=1e-8)]}
    journal.close()
    ceiling, owed = ob.amount_rao(0.05, 147.6), ob.amount_rao(0.01, 147.6)
    _quiet_chain(monkeypatch, FakeChain(stake_rao=50 * ALPHA, owners=OWNERS))
    # Its order ended (retired, or capped at 0): no period to come; its work awaiting audit is still kept.
    _view(monkeypatch, rails={PAID: WORK}, ceilings=priced, ended=(PAID,))
    receipt, _ = _collect(tmp_path, journal.path, archives)
    kept = receipt["kept_by_task"][PAID]
    assert (kept["ahead_periods"], kept["ahead_rao"], kept["ended"]) == (0, 0, True)
    assert kept["unsettled_rao"] == 40 * ceiling and kept["owed_rao"] == owed
    assert kept["kept_rao"] == owed + 40 * ceiling == receipt["kept_rao"]
    assert receipt["sources"]["ended_orders"] == {PAID: {"last_period": WORK, "released": False}}
    from reliquary.ledger import cli

    assert "+ to come 0.000000000 (order ended, none)" in cli.render_burn(receipt, capped=True)
    # Past the audit days (one here) with no later archive: released, it keeps what it is owed and no more.
    receipt, _ = _collect(tmp_path, journal.path, archives, unsettled_days=1.0)
    kept = receipt["kept_by_task"][PAID]
    assert (kept["ahead_periods"], kept["ahead_rao"], kept["unsettled_rao"]) == (0, 0, 0)
    assert kept["kept_rao"] == owed == kept["owed_before_window_rao"] == receipt["kept_rao"]
    assert receipt["sources"]["ended_orders"] == {PAID: {"last_period": WORK, "released": True}}
    assert receipt["surplus_rao"] == 50 * ALPHA - owed and receipt["planned_rao"] == 5 * ALPHA
    # The same order open: its periods to come again, whatever the audit days.
    _view(monkeypatch, rails={PAID: WORK}, ceilings=priced)
    receipt, _ = _collect(tmp_path, journal.path, archives, unsettled_days=1.0)
    assert receipt["kept_by_task"][PAID]["ended"] is False and receipt["sources"]["ended_orders"] == {}
    assert receipt["kept_by_task"][PAID]["ahead_rao"] == 40 * (ceiling + 1)


def test_a_closing_document_ends_an_order_the_registry_still_shows_open(monkeypatch, journal):
    from reliquary.ledger import cli, sources

    priced = {PAID: [ob.Ceiling(miner_alpha_per_period=147.6, max_price_pool_share_per_token=1e-8)]}
    view = sources.RegistryView(ceilings=priced, pay_ceilings={PAID: 0.05}, floored=[], collector_tasks=[PAID],
                                collector_from={PAID: WORK}, present=True, period_ceilings={PAID: 0.05})
    for closings, ended in (([], {}), ([PAID], {PAID: {"last_period": WORK + 2, "released": True}})):
        async def read(**_):
            used = {"settled": [(PAID, WORK), (PAID, WORK + 2)], "closings": list(closings)}
            return SimpleNamespace(anomalies=[], obligations=[]), {PAID: WORK}, view, used

        async def none_paid(*, strict, **_):
            return 0

        monkeypatch.setattr(cli, "_collector_ledger", read)
        monkeypatch.setattr(cli, "_published_transfers", none_paid)
        held = asyncio.run(cli.surplus_inputs(journal, now=NOW, archives="r2", prices="registry", strict=True,
                                              unsettled_days=1.0))
        assert held["used"]["ended_orders"] == ended and held["bounds"][PAID].ended is bool(ended)
        assert (PAID in held["unsettled"]) is not bool(ended)


@pytest.mark.parametrize(("status", "archive_count", "archive_late", "released"), [
    ((True, "drained", 3), 3, False, True),
    ((False, "retired", None), 3, False, False),
    ((False, "unreadable", None), 3, False, False),
    ((True, "drained", None), 3, False, False),
    ((True, "drained", 3), 2, False, False),
    ((True, "drained", 3), 3, True, False),
])
def test_a_retired_corpus_order_needs_drain_and_its_archives_for_early_release(
        tmp_path, monkeypatch, journal, status, archive_count, archive_late, released):
    from reliquary.ledger import cli, sources

    priced = {PAID: [ob.Ceiling(miner_alpha_per_period=147.6, max_price_pool_share_per_token=1e-8)]}
    view = sources.RegistryView(ceilings=priced, pay_ceilings={PAID: 0.05}, floored=[], collector_tasks=[PAID],
                                collector_from={PAID: WORK}, period_ceilings={PAID: 0.05}, retired_tasks=(PAID,),
                                ended_tasks=(PAID,), retired_jobs={PAID: "job-paid"})
    body = {"task_id": PAID, "job_id": "job-paid", "work_period": WORK, "rewards_by_hotkey": {"5A": 0.01},
            "cap": 0.05, "budget": 0.05, "max_price_per_token": 1e-8, "verdicts": archive_count,
            "settled_at": NOW + 1 if archive_late else NOW - 60}
    archives = _archives(tmp_path, [(PAID, WORK, body)])

    async def registry():
        return view

    async def none_paid(**_):
        return 0

    def job_drain(api, job_id):
        assert (api, job_id) == ("https://api.test", "job-paid")
        return status

    monkeypatch.setattr(sources, "read_registry_ceilings", registry)
    monkeypatch.setattr(sources, "job_drain", job_drain)
    monkeypatch.setattr(cli, "_published_transfers", none_paid)
    held = asyncio.run(cli.surplus_inputs(journal, now=NOW, archives=str(archives), prices="registry",
                                         strict=True, api="https://api.test"))
    assert held["used"]["ended_orders"][PAID]["released"] is released
    assert (PAID in held["unsettled"]) is not released
    if released:
        assert sum(o.amount_rao for o in held["ledger"].obligations) == ob.amount_rao(0.01, 147.6)


def test_the_ledger_read_names_the_orders_whose_closing_document_is_there(tmp_path, monkeypatch):
    from reliquary.infrastructure.corpus_closing_store import CLOSING_SCHEMA
    from reliquary.ledger import cli, sources

    body = {"task_id": PAID, "job_id": PAID, "work_period": WORK, "rewards_by_hotkey": {"5A": 0.01}, "cap": 0.5,
            "budget": 0.5, "max_price_per_token": 1e-8, "settled_at": cp.period_end(WORK) + 600}
    archives = _archives(tmp_path, [(PAID, WORK, body)])
    priced = {PAID: [ob.Ceiling(miner_alpha_per_period=147.6, max_price_pool_share_per_token=1e-8)]}

    async def read(**_):
        return sources.RegistryView(ceilings=priced, pay_ceilings={PAID: 0.05}, floored=[], collector_tasks=[PAID],
                                    collector_from={PAID: WORK}, present=True, contract_tasks=(PAID,),
                                    period_ceilings={PAID: 0.05})

    monkeypatch.setattr(sources, "read_registry_ceilings", read)

    def used():
        return asyncio.run(cli._collector_ledger(now=NOW, pay_day=ob.utc_day(NOW), terms=ob.PayTerms(),
                                                 archives=str(archives), prices="registry", api=None,
                                                 history_days=0, only_collector=True))[3]

    assert used()["closings"] == [] and used()["settled"] == [(PAID, WORK)]
    (archives / "closings").mkdir()
    (archives / "closings" / f"{PAID}.json").write_text(json.dumps({
        "schema": CLOSING_SCHEMA, "task_id": PAID, "residual_debts_by_hotkey": {}, "closed_at": NOW - 3600}))
    assert used()["closings"] == [PAID]


def test_published_transfers_stop_the_burn_when_the_registry_shows_no_rail(tmp_path, monkeypatch, journal):
    journal.close()
    cli = _quiet_chain(monkeypatch, FakeChain(stake_rao=8 * ALPHA, owners=OWNERS))
    _view(monkeypatch)
    archives = _archives(tmp_path, {})
    receipt, _ = _collect(tmp_path, journal.path, archives)
    assert receipt["stopped"] is None and receipt["planned_rao"] == 5 * ALPHA
    assert receipt["sources"]["published_transfers"] == 0

    async def two_paid(*, strict, **_):
        return 2

    monkeypatch.setattr(cli, "_published_transfers", two_paid)
    receipt, _ = _collect(tmp_path, journal.path, archives)
    assert "a collector rail has run" in receipt["stopped"] and receipt["planned_rao"] == 0
    assert receipt["surplus_rao"] == 0 and receipt["sources"]["published_transfers"] == 2


def test_the_index_says_how_many_transfers_were_paid_and_an_execution_must_read_it(monkeypatch):
    from reliquary.ledger import cli, receipts
    from tests.unit.test_ledger_payout import _published

    bucket = _published(monkeypatch)
    assert asyncio.run(receipts.published_transfers()) == 0             # no index yet
    key = (receipts.PUBLIC_PREFIX + "transfers/2026-12-05/{}.json").format
    index = {"schema": receipts.INDEX_SCHEMA, "receipts": [
        {"key": key("a"), "transfers": 2, "paid_batches": ["0x01"]}, {"key": key("b"), "transfers": None},
        {"key": key("c"), "burned_rao": 5, "transfers": 0}, {"key": key("d"), "transfers": 1}]}
    bucket.objects[receipts.INDEX_KEY] = (json.dumps(index).encode(), '"1"')
    assert asyncio.run(receipts.published_transfers()) == 3
    assert asyncio.run(receipts.published_batches()) == {"0x01"}
    assert asyncio.run(cli._published_transfers(strict=True)) == 3
    # A count that is not a whole number, zero or more, is not added up: the index does not read as one, and
    # an execution stops on it as on an index it cannot read.
    for transfers in (True, "2", 2.0, -1):
        odd = {**index, "receipts": [*index["receipts"], {"key": key("e"), "transfers": transfers}]}
        bucket.objects[receipts.INDEX_KEY] = (json.dumps(odd).encode(), '"2"')
        for read in (receipts.published_transfers, lambda: cli._published_transfers(strict=True)):
            with pytest.raises(receipts.NotAnIndex, match="e.json is not a whole number, zero or more"):
                asyncio.run(read())
        assert asyncio.run(cli._published_transfers(strict=False)) is None
    bucket.objects[receipts.INDEX_KEY] = (json.dumps(index).encode(), '"3"')

    async def broken():
        raise ConnectionError("the bucket is away")

    monkeypatch.setattr(receipts, "published_transfers", broken)
    assert asyncio.run(cli._published_transfers(strict=False)) is None    # a dry run goes on, unchecked
    with pytest.raises(ConnectionError):
        asyncio.run(cli._published_transfers(strict=True))                # an execution does not


# -- where the burn reads the published index, and when it must have read it ---------------------------------------

ACCOUNT = "0f1e2d3c4b5a69788796a5b4c3d2e1f0"
PUBLISH_ENV = {"RELIQUARY_PAYOUT_PUBLISH_ACCESS_KEY_ID": "publish-key",
               "RELIQUARY_PAYOUT_PUBLISH_SECRET_ACCESS_KEY": "publish-secret",
               "RELIQUARY_PAYOUT_PUBLISH_SESSION_TOKEN": "publish-token",
               "RELIQUARY_PAYOUT_PUBLISH_ACCOUNT_ID": ACCOUNT,
               "RELIQUARY_PAYOUT_PUBLISH_BUCKET": "receipts-bucket"}


@pytest.fixture()
def no_publishing(monkeypatch):
    """No publishing identity, account or bucket in the environment, and no endpoint."""
    for name in (*PUBLISH_ENV, "R2_ENDPOINT_URL"):
        monkeypatch.delenv(name, raising=False)


def _unreadable(kind):
    """An index read that fails as the bucket fails, each answer naming the storage account."""
    from botocore.exceptions import ClientError

    from reliquary.ledger.receipts import NotAnIndex

    error, said = {
        "refused": (ClientError({"Error": {"Code": "AccessDenied", "Message": f"no access in {ACCOUNT}"},
                                 "ResponseMetadata": {"HTTPStatusCode": 403}}, "GetObject"),
                    "the bucket refused the credentials it was read with: AccessDenied, HTTP 403, on GetObject"),
        "away": (ConnectionError(f"Could not connect to https://{ACCOUNT}.r2.cloudflarestorage.com/reliquary"),
                 "ConnectionError, the bucket's answer left out"),
        "not an index": (NotAnIndex(f"its receipts are not a list (read in {ACCOUNT})"),
                         "the object does not read as the index of published receipts"),
    }[kind]

    async def read(**_):
        raise error

    return read, said


def _burn_cli(tmp_path, monkeypatch, chain, journal_path, *extra, read):
    """burn-surplus through its command, no task on the rail, the published index read by ``read``: (the
    command's result, the receipt it wrote, or None)."""
    from typer.testing import CliRunner

    from reliquary.ledger import cli, receipts, sources

    real = cli._published_transfers
    _quiet_chain(monkeypatch, chain)
    monkeypatch.setattr(cli, "_published_transfers", real)
    monkeypatch.setattr(receipts, "published_transfers", read)
    _view(monkeypatch)

    class NoArchives:
        async def refs(self, **_):
            return []

        async def closings(self, tasks, **_):
            return sources.ClosingsRead(found={})

    monkeypatch.setattr(sources, "BucketArchives", NoArchives)
    monkeypatch.setattr(cli, "_wallet_signer", lambda *a, **kw: FakeSigner())
    folder = tmp_path / f"receipts-{len(list(tmp_path.iterdir()))}"
    result = CliRunner().invoke(cli.ledger_app, [
        "burn-surplus", "--collector-coldkey", COLLECTOR, "--collector-hotkey", COLLECTOR_HOT, "--cap", "5",
        "--journal", str(journal_path), "--receipts", str(folder), *extra])
    written = sorted(folder.glob("*.json"))
    return result, (json.loads(written[-1].read_text()) if written else None)


@pytest.mark.parametrize("kind", ["refused", "away", "not an index"])
def test_an_amount_to_sign_is_given_only_once_the_published_index_is_read(tmp_path, monkeypatch, journal,
                                                                         no_publishing, kind):
    read, said = _unreadable(kind)
    journal.close()
    # A dry run with a payer: the amount it prints is the one the collector's coldkey signs.
    payers = _payer_journal(tmp_path)
    payers.close()
    result, receipt = _burn_cli(tmp_path, monkeypatch, ProxyChain(stake_rao=8 * ALPHA, owners=OWNERS), payers.path,
                                "--payer", PAYER, read=read)
    assert result.exit_code == 3, result.output
    assert receipt["stopped"] == ("what the collector owes cannot be known: the published index of receipts could "
                                  f"not be read where the pass publishes it ({said}): the transfers the collector "
                                  "paid are not known. Nothing is burned")
    assert receipt["planned_rao"] == 0 == receipt["surplus_rao"] and receipt["sources"]["published_transfers"] is None
    assert receipt["collector_stake_rao"] == 8 * ALPHA and "this pass burns 0.000000000 alpha" in result.output
    # An execution: nothing is signed.
    chain = FakeChain(stake_rao=8 * ALPHA, owners=OWNERS)
    executed, burned = _burn_cli(tmp_path, monkeypatch, chain, journal.path, "--execute", "--wallet-name", "test",
                                 "--confirm-rao", str(5 * ALPHA), read=read)
    assert executed.exit_code == 3 and said in burned["stopped"] and burned["planned_rao"] == 0
    assert chain.submitted == []
    # The bucket's own answer is never said: it names the storage account.
    for output, written in ((result.output, receipt), (executed.output, burned)):
        assert ACCOUNT not in output and ACCOUNT not in json.dumps(written)
    # A dry run without a payer is a preview: it goes on without the index, unchecked.
    preview, seen = _burn_cli(tmp_path, monkeypatch, FakeChain(stake_rao=8 * ALPHA, owners=OWNERS), journal.path,
                              read=read)
    assert preview.exit_code == 0 and seen["stopped"] is None and seen["planned_rao"] == 5 * ALPHA
    assert seen["sources"]["published_transfers"] is None


def test_the_burn_reads_the_index_where_the_pass_publishes_it(tmp_path, monkeypatch, journal, no_publishing):
    journal.close()
    asked = []

    async def read(**index):
        asked.append(index)
        return 0

    def run(*extra):
        return _burn_cli(tmp_path, monkeypatch, FakeChain(stake_rao=8 * ALPHA, owners=OWNERS), journal.path, *extra,
                         read=read)

    def said(result) -> str:
        # The error's box, its colours and its line breaks taken out: the words alone.
        return "".join(re.sub(r"\x1b\[[0-9;]*m", "", result.output).replace("│", " ").split())

    # No publishing identity: the archives' bucket, with the environment's identity, as the pass reads it then.
    result, receipt = run()
    assert result.exit_code == 0 and asked == [{"bucket": None}], result.output
    # With one: in its storage account and its bucket, with its key, its secret and its token.
    for name, value in PUBLISH_ENV.items():
        monkeypatch.setenv(name, value)
    result, receipt = run()
    assert result.exit_code == 0 and receipt["stopped"] is None, result.output
    assert asked[-1] == {"bucket": "receipts-bucket", "access_key_id": "publish-key",
                         "secret_access_key": "publish-secret", "session_token": "publish-token",
                         "account_id": ACCOUNT}
    result, _ = run("--bucket", "named-bucket")
    assert result.exit_code == 0 and asked[-1]["bucket"] == "named-bucket" and asked[-1]["account_id"] == ACCOUNT
    # Refused before anything is read: the publishing account with no bucket named for it, or without the whole
    # publishing identity (the environment's credentials are the archives'), or with an endpoint of its own.
    read_so_far = len(asked)
    refusals = [({"RELIQUARY_PAYOUT_PUBLISH_BUCKET": None}, "RELIQUARY_PAYOUT_PUBLISH_BUCKET"),
                ({"RELIQUARY_PAYOUT_PUBLISH_ACCESS_KEY_ID": None, "RELIQUARY_PAYOUT_PUBLISH_SECRET_ACCESS_KEY": None,
                  "RELIQUARY_PAYOUT_PUBLISH_SESSION_TOKEN": None}, "notwiththearchives'credentials"),
                ({"RELIQUARY_PAYOUT_PUBLISH_SECRET_ACCESS_KEY": None}, "RELIQUARY_PAYOUT_PUBLISH_SECRET_ACCESS_KEY"),
                ({"R2_ENDPOINT_URL": "https://elsewhere.example"}, "R2_ENDPOINT_URL")]
    for changes, named in refusals:
        with monkeypatch.context() as env:
            for name, value in changes.items():
                env.delenv(name) if value is None else env.setenv(name, value)
            refused, written = run()
        assert refused.exit_code == 2 and named in said(refused), refused.output
        assert written is None and ACCOUNT not in refused.output
    assert len(asked) == read_so_far


# -- a burn the collector's coldkey signed outside the journal, recorded from the chain -------------------------------

BURN_HASH = "0x" + "ab" * 32


def _signed_outside(chain, amount=3 * ALPHA, *, at=NOW, **land):
    """A burn_alpha of the collector's stake landed on the chain by its coldkey, outside any journal. Returns
    its block. The coldkey's nonce is its own: the journal's signing account keeps its."""
    nonce = chain.nonce
    signed = po.SignedBatch(extrinsic_hash=BURN_HASH, nonce=99, era_block=chain.head, era_period=64,
                            payload={"burn_rao": amount})
    FakeChain.land(chain, signed, **land)      # signed by the coldkey itself: no proxy call around it
    chain.nonce = nonce
    chain.times = {chain.head: at}
    return chain.head


def _record(journal, chain, block, *, execute=True, config=None, extrinsic_hash=BURN_HASH):
    return asyncio.run(sp.record_burn(journal=journal, chain=chain, config=config or _config(payer=PAYER),
                                      extrinsic_hash=extrinsic_hash, block=block, now=NOW, execute=execute))


def test_a_burn_signed_outside_the_journal_is_recorded_from_the_chain_once(tmp_path):
    handle = _payer_journal(tmp_path)
    try:
        chain = ProxyChain(stake_rao=20 * ALPHA, owners=OWNERS)
        block = _signed_outside(chain)
        preview = _record(handle, chain, block, execute=False)
        assert preview["stopped"] is None and preview["burned"]["rao"] == 3 * ALPHA and handle.batches() == []
        receipt = _record(handle, chain, block)
        (batch,) = handle.batches()
        # Final at once, as the chain shows it; no nonce of the journal's signing account.
        assert (batch["kind"], batch["state"], batch["burn_rao"]) == (po.KIND_BURN, po.BATCH_FINALIZED, 3 * ALPHA)
        assert batch["nonce"] is None and batch["extrinsic_hash"] == BURN_HASH and handle.expected_nonce() == 0
        # The receipt and the journal say who signed it and what it called.
        (entry,) = receipt["batches"]
        assert (entry["signed_by"], entry["call"]) == (COLLECTOR, "SubtensorModule.burn_alpha")
        assert f"SubtensorModule.burn_alpha signed by {COLLECTOR} (the collector's coldkey)" in batch["detail"]
        assert receipt["burned"] == {"burns": 1, "rao": 3 * ALPHA, "alpha": 3.0, "fee_tao_rao": 90_000,
                                     "fee_tao": 90_000 / ALPHA}
        assert receipt["reported_batch_ids"] == [batch["batch_id"]] and receipt["pass_day"] == "2026-11-28"
        assert handle.burned_on(date(2026, 11, 28)) == 3 * ALPHA and handle.decisions()[-1]["kind"] == "record-burn"
        # It is entered once: the same extrinsic again is refused, by the pass and by the journal.
        again = _record(handle, chain, block)
        assert "in the journal already" in again["stopped"] and len(handle.batches()) == 1
        with pytest.raises(po.PayoutError, match="in the journal already"):
            handle.record_burn("twice", date(2026, 11, 28), po.Inclusion(block_number=block, block_hash="0x0", success=True),
                               extrinsic_hash=BURN_HASH.upper().replace("0X", "0x"), burned_rao=1, detail="x")
    finally:
        handle.close()


def test_a_recorded_burn_counts_against_its_days_cap(journal):
    chain = FakeChain(stake_rao=20 * ALPHA, owners=OWNERS)
    block = _signed_outside(chain, 2 * ALPHA)
    _record(journal, chain, block, config=_config())
    preview = _burn(journal, chain, execute=False)
    assert preview["burned_today_rao"] == 2 * ALPHA and preview["planned_rao"] == 3 * ALPHA     # the cap is 5
    # Recorded under the day of its block, not the day it is entered.
    other = date(2026, 11, 27)
    assert journal.burned_on(other) == 0


_BURNED = {"module": "SubtensorModule", "event": "AlphaBurned"}
_OK = {"module": "System", "event": "ExtrinsicSuccess", "attributes": {}}


@pytest.mark.parametrize("land, why", [
    ({"success": False}, "did not succeed"),
    ({"events": [], "outcome": None}, "did not succeed"),
    ({"events": [_OK]}, "0 AlphaBurned event(s)"),
    ({"events": [{**_BURNED, "attributes": [COLLECTOR, COLLECTOR_HOT, ALPHA, 81]}] * 2 + [_OK]}, "2 AlphaBurned"),
    ({"events": [{**_BURNED, "attributes": ["5Other", COLLECTOR_HOT, ALPHA, 81]}, _OK]}, "not the collector's"),
    ({"events": [{**_BURNED, "attributes": [COLLECTOR, "5OtherHot", ALPHA, 81]}, _OK]}, "not the collector's"),
    ({"events": [{**_BURNED, "attributes": [COLLECTOR, COLLECTOR_HOT, ALPHA, 82]}, _OK]}, "on subnet 82"),
    ({"events": [{**_BURNED, "attributes": [COLLECTOR, COLLECTOR_HOT, 0, 81]}, _OK]}, "of a positive amount"),
    ({"events": [{**_BURNED, "attributes": [COLLECTOR, COLLECTOR_HOT]}, _OK]}, "could not be read"),
    # An extrinsic that burned and also moved stake is not a burn alone.
    ({"events": [{**_BURNED, "attributes": [COLLECTOR, COLLECTOR_HOT, ALPHA, 81]},
                 {"module": "SubtensorModule", "event": "StakeTransferred",
                  "attributes": [COLLECTOR, "5Else", COLLECTOR_HOT, 81, 81, ALPHA]}, _OK]},
     "did more than burn: it also shows SubtensorModule.StakeTransferred"),
    ({"events": [{**_BURNED, "attributes": [COLLECTOR, COLLECTOR_HOT, ALPHA, 81]},
                 {"module": "SubtensorModule", "event": "StakeMoved", "attributes": []}, _OK]}, "did more than burn"),
])
def test_only_a_burn_of_the_collectors_stake_that_the_chain_shows_is_recorded(tmp_path, land, why):
    handle = _payer_journal(tmp_path)
    try:
        chain = ProxyChain(stake_rao=20 * ALPHA, owners=OWNERS)
        block = _signed_outside(chain, **land)
        receipt = _record(handle, chain, block)
        assert why in receipt["stopped"] and "Nothing is recorded" in receipt["stopped"]
        assert handle.batches() == [] and receipt["burned"]["rao"] == 0
    finally:
        handle.close()


def test_a_burn_is_recorded_only_from_the_finalized_block_named_into_the_journal_it_belongs_to(tmp_path, journal):
    handle = _payer_journal(tmp_path)
    try:
        chain = ProxyChain(stake_rao=20 * ALPHA, owners=OWNERS)
        block = _signed_outside(chain)
        assert "does not hold extrinsic" in _record(handle, chain, block - 1)["stopped"]
        assert "does not hold extrinsic" in _record(handle, chain, block, extrinsic_hash="0x" + "cd" * 32)["stopped"]
        assert "is not final yet" in _record(handle, chain, block + 1)["stopped"]
        # A journal another account signs, or one never initialised, records nothing.
        assert "not by 5Payer" in _record(journal, chain, block)["stopped"]
        empty = po.Journal(tmp_path / "empty.sqlite")
        try:
            assert "not initialised" in _record(empty, chain, block)["stopped"]
        finally:
            empty.close()
        assert handle.batches() == [] and journal.batches() == []
        with pytest.raises(po.PayoutError, match="open for writing"):
            _record(handle.snapshot(), chain, block)
    finally:
        handle.close()


def test_burn_record_is_a_dry_run_by_default_and_writes_a_burn_receipt(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    chain = ProxyChain(stake_rao=20 * ALPHA, owners=OWNERS)
    block = _signed_outside(chain)
    cli = _quiet_chain(monkeypatch, chain)
    monkeypatch.setattr(cli.time, "time", lambda: NOW)
    path = tmp_path / "payer.sqlite"
    _payer_journal(tmp_path).close()
    args = ["burn-record", BURN_HASH, "--block", str(block), "--collector-coldkey", COLLECTOR, "--collector-hotkey",
            COLLECTOR_HOT, "--payer", PAYER, "--journal", str(path), "--receipts", str(tmp_path / "r")]
    dry = CliRunner().invoke(cli.ledger_app, args)
    assert dry.exit_code == 0 and "dry run: nothing written" in dry.output, dry.output
    done = CliRunner().invoke(cli.ledger_app, args + ["--execute"])
    assert done.exit_code == 0 and f"{3 * ALPHA} rao" in done.output, done.output
    (receipt,) = (tmp_path / "r").glob("burn-2026-11-28-execute-*.json")
    written = json.loads(receipt.read_text())
    assert written["schema"] == sp.SURPLUS_RECEIPT_SCHEMA and written["burned"]["rao"] == 3 * ALPHA
    assert CliRunner().invoke(cli.ledger_app, args + ["--execute"]).exit_code == 3      # entered once
    assert CliRunner().invoke(cli.ledger_app, args[:2] + ["--block", "0"] + args[4:]).exit_code == 2


def test_a_recorded_burn_is_counted_on_the_day_of_its_block_not_the_day_it_is_entered(journal):
    chain = FakeChain(stake_rao=20 * ALPHA, owners=OWNERS)
    block = _signed_outside(chain, 2 * ALPHA, at=NOW - 86_400)
    receipt = _record(journal, chain, block, config=_config())
    assert receipt["pass_day"] == "2026-11-27" and journal.burned_on(date(2026, 11, 27)) == 2 * ALPHA
    preview = _burn(journal, chain, execute=False)
    assert preview["burned_today_rao"] == 0 and preview["planned_rao"] == 5 * ALPHA


def test_a_burn_a_delegate_signed_is_recorded_as_such_and_one_of_unreadable_origin_is_not(tmp_path):
    handle = _payer_journal(tmp_path)
    try:
        chain = ProxyChain(stake_rao=20 * ALPHA, owners=OWNERS)
        events = [{**_BURNED, "attributes": [COLLECTOR, COLLECTOR_HOT, ALPHA, 81]},
                  {"module": "Proxy", "event": "ProxyExecuted", "attributes": {"result": {"Ok": ()}}},
                  {"module": "Utility", "event": "BatchCompleted", "attributes": {}}, _OK]
        block = _signed_outside(chain, events=events)
        chain.origins = {BURN_HASH: None}
        assert "signer and the call" in _record(handle, chain, block)["stopped"] and handle.batches() == []
        chain.origins = {BURN_HASH: {"signer": "5Delegate", "call": "Proxy.proxy", "nonce": 4}}
        receipt = _record(handle, chain, block)
        (entry,) = receipt["batches"]
        assert receipt["stopped"] is None and (entry["signed_by"], entry["call"]) == ("5Delegate", "Proxy.proxy")
        assert "not the collector's coldkey: a delegate of it" in handle.batches()[0]["detail"]
        assert receipt["burned"]["rao"] == ALPHA
    finally:
        handle.close()
