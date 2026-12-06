"""An RL task priced by contract on the collector rail writes its closing (``corpus_closing_store``) once nothing can
still pay: its envs' residual debts per hotkey, which the payer takes from the task's held J+2 pay (#683)."""
from __future__ import annotations

import asyncio
import math
from fractions import Fraction

import pytest

from reliquary.corpus.order_contracts import EXIT_NOTICE_SECONDS, REPLACEMENT_WINDOW_SECONDS
from reliquary.infrastructure.corpus_closing_store import CLOSING_SCHEMA
from reliquary.ledger import obligations as ob
from reliquary.ledger import sources
from reliquary.validator import corpus_periods as cp
from reliquary.validator.corpus_period_settlement import write_closing_document
from reliquary.validator.rl_ledger import LedgerConfig, RlPayLedger
from tests.unit.test_rl_contracts import Clock, ask, book_for, close_window, contracts_for
from tests.unit.test_rl_submit import ENV, NOW, service  # noqa: F401

TASK = "order-train-t1"


def _debt_scenario(tmp_path):
    """A leaves its contract after its replacement B costs more than A holds: A owes its unsettled pay (3e-4)."""
    clock = Clock()
    auctions = contracts_for(clock)
    book = book_for(tmp_path, clock, auctions)
    ledger = RlPayLedger(book, service(book, probation_groups=0), None,
                         LedgerConfig(task_id=TASK, cap=0.5, collector_from=0), clock=clock)
    ledger.auctions = auctions
    auctions.post_ask(ENV, "A", 0.3, 16)
    auctions.post_ask(ENV, "B", 0.9, 8)
    close_window(auctions, clock)
    held = book.grant([ask("A", [1])])[0].leases[0]
    book.submit(held.lease_id, "A", in_zone=True)
    with book.transaction():
        for seq, amount in enumerate([2e-4, 1e-4]):
            book.db.execute("INSERT INTO rl_accruals(seq, lease_id, hotkey, environment, kind, at, period, "
                            "matched_tokens, token_price, amount, status, budget_tokens) "
                            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                            (seq, f"l{seq}", "A", ENV, "trained", NOW, 0, 100, 3e-7, amount, "accrued", 100.0))
    assert auctions.exit(ENV, "A") is None
    clock.t += EXIT_NOTICE_SECONDS + 1
    auctions.view()
    assert book.grant([ask("B", [2])])[0].leases
    clock.t += REPLACEMENT_WINDOW_SECONDS + 1
    auctions.view()
    return book, auctions, ledger, clock


def test_the_residual_sums_the_envs_debts_once_the_contracts_end(tmp_path):
    book, auctions, _, _ = _debt_scenario(tmp_path)
    try:
        # Emission 1 alpha per period: the debt in alpha is the debt in pool share.
        assert auctions.residual_debts_by_hotkey() == pytest.approx({"A": 3e-4})
        assert all(c.phase == "ended" for c in auctions.auctions.values())
    finally:
        book.close()
    assert contracts_for(Clock(), pricing="auction").residual_debts_by_hotkey() is None


def _stopped(ledger, auctions, clock):
    """The order retired, every lease closed, every accrual settled and published, the stop's period closed."""
    auctions.retire()
    stop = ledger.stopped_at(clock.t)
    assert stop is not None
    with ledger.book.transaction():
        ledger.book.db.execute("UPDATE rl_leases SET state='expired' WHERE state='open'")
        ledger.book.db.execute("UPDATE rl_accruals SET status='settled'")
        ledger.book.db.execute("DELETE FROM rl_buffer")
    ledger.settled_through = cp.period_of(stop)
    return cp.period_end(cp.period_of(stop)) + ledger.config.slack_s + 1


def test_a_closing_is_ready_once_nothing_can_still_pay_and_written_once(tmp_path):
    book, auctions, ledger, clock = _debt_scenario(tmp_path)
    try:
        assert not ledger.closing_ready(clock.t)                   # still running
        after = _stopped(ledger, auctions, clock)
        assert not ledger.closing_ready(after - 2)                 # the stop's period has not closed past the margin
        assert ledger.closing_ready(after)
        db = book.db
        for blocker, undo in (
                ("UPDATE rl_accruals SET status='accrued' WHERE seq=0", "UPDATE rl_accruals SET status='settled'"),
                ("INSERT INTO rl_pay_carry(hotkey, origin_period, amount) VALUES('A', 1, 0.1)",
                 "DELETE FROM rl_pay_carry"),
                ("INSERT INTO rl_pay_periods(work_period, entry_period, doc, published) VALUES(1, 2, '{}', 2)",
                 "DELETE FROM rl_pay_periods"),
                ("UPDATE rl_leases SET state='open'", "UPDATE rl_leases SET state='expired'")):
            with book.transaction():
                db.execute(blocker)
            assert not ledger.closing_ready(after), blocker
            with book.transaction():
                db.execute(undo)
        assert ledger.closing_ready(after)
        ledger.settled_through = cp.period_of(ledger.stopped_at(after)) - 1
        assert not ledger.closing_ready(after)                     # its period not settled yet
        ledger.settled_through += 1
        ledger.mark_closing_written(after)
        assert not ledger.closing_ready(after) and ledger.closing_written_at() == after
    finally:
        book.close()


def test_no_closing_for_an_auction_or_a_task_on_the_weights(tmp_path):
    book, auctions, ledger, clock = _debt_scenario(tmp_path)
    try:
        after = _stopped(ledger, auctions, clock)
        native = RlPayLedger(book, ledger.submissions, None, LedgerConfig(task_id=TASK, cap=0.5), clock=clock)
        native.auctions, native.settled_through = auctions, ledger.settled_through
        assert ledger.closing_ready(after) and not native.closing_ready(after)
        auction = RlPayLedger(book, ledger.submissions, None, LedgerConfig(task_id=TASK, cap=0.5, collector_from=0),
                              clock=clock)
        auction.auctions, auction.settled_through = contracts_for(clock, pricing="auction"), ledger.settled_through
        assert not auction.closing_ready(after)
    finally:
        book.close()


class Closings:
    def __init__(self):
        self.written: dict[str, dict] = {}

    async def write_once(self, task_id, document):
        if task_id in self.written:
            return False
        self.written[task_id] = document
        return True


def _archive(work_period, rewards, *, written):
    doc = {"schema": "reliquary/rl-async-period/v1", "task_id": TASK, "mechanism": "rl-async",
           "work_period": work_period, "entry_period": work_period + 1, "rewards_by_hotkey": rewards,
           "accrued_by_hotkey": rewards, "accrued_total": math.fsum(rewards.values()), "scale": 1.0, "cap": 0.5,
           "groups": 1, "matched_tokens": 1000, "job_id": TASK, "payout_rail": "collector",
           "max_price_per_token": 1e-6, "pricing": "contract", "outstanding_debts_by_coldkey": {},
           "outstanding_debts_observed_at": written}
    return ob.ArchiveRef(task_id=TASK, work_period=work_period, entry_period=work_period + 1, document=doc,
                         settled_at=written)


def test_the_payer_holds_an_rl_contract_until_its_closing_then_takes_the_debt(tmp_path):
    book, auctions, ledger, clock = _debt_scenario(tmp_path)
    try:
        after = _stopped(ledger, auctions, clock)
        closings = Closings()
        assert asyncio.run(write_closing_document(closings, auctions.residual_debts_by_hotkey, TASK, TASK))
    finally:
        book.close()
    document = closings.written[TASK]
    assert document["schema"] == CLOSING_SCHEMA and document["pricing"] == "contract"
    assert document["residual_debts_by_hotkey"] == pytest.approx({"A": 3e-4})
    closing = sources.closing_of(TASK, document, closed_at=after)
    assert closing is not None

    first = 100
    refs = [_archive(first, {"A": 4e-4, "B": 1e-4}, written=after - 100),
            _archive(first + 1, {"A": 4e-4}, written=after + 100)]       # written after the closing
    ceiling = ob.Ceiling(miner_alpha_per_period=1.0, max_price_pool_share_per_token=1e-6,
                         pricing=ob.PRICING_AUCTION)
    common = dict(ceilings={TASK: [ceiling]}, rails={TASK: first}, contracts=(TASK,))
    held = ob.build_ledger(refs, **common, closings={})
    assert held.contract_holds == {TASK: ob.CLOSING_MISSING}
    paid = ob.build_ledger(refs, **common, closings={TASK: closing})
    assert paid.contract_holds == {}
    (offset,) = paid.offsets
    # A's debt (3e-4) taken from its pay in the archive written by the closing, at most half of what it earned
    # there (4e-4 / 2); the later archive is neither taken from nor counted.
    assert (offset.hotkey, offset.work_period) == ("A", first)
    assert ob.MAX_TASK_SHARE == 0.5 and offset.alpha_per_share == 1.0
    assert offset.offset_rao == ob.amount_rao(Fraction(ob.MAX_TASK_SHARE) * Fraction(4e-4), Fraction(1)) > 0
    assert offset.amount_rao == offset.gross_rao - offset.offset_rao > 0
    later = [o for o in paid.obligations if o.hotkey == "A" and o.work_period == first + 1]
    assert later and later[0].offset_rao == 0


def test_the_ledger_loop_writes_the_closing_once_after_it_publishes():
    from types import SimpleNamespace

    from reliquary.validator.rl_async_service import rl_async_loops

    calls, ready = [], iter([False, True, False])
    marked = []
    ledger = SimpleNamespace(ingest=lambda: 0, settle=lambda: calls.append("settle") or [],
                             config=SimpleNamespace(task_id=TASK),
                             auctions=SimpleNamespace(residual_debts_by_hotkey=lambda: {"A": 1e-4}),
                             closing_ready=lambda: next(ready, False),
                             mark_closing_written=lambda: marked.append(True))

    async def publish(archives):
        calls.append("publish")

    ledger.publish = publish
    closings = Closings()

    async def run():
        loops = rl_async_loops(SimpleNamespace(ledger=ledger), archives=object(), closings=closings,
                               every={"ledger": 0.01})
        task = asyncio.ensure_future(loops[2])                                     # the ledger loop
        for _ in range(100):
            await asyncio.sleep(0.01)
            if calls.count("publish") >= 4:
                break
        task.cancel()
        for other in loops[:2] + loops[3:]:
            other.close()
        await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())
    assert list(closings.written) == [TASK] and marked == [True]
    assert closings.written[TASK]["residual_debts_by_hotkey"] == {"A": 1e-4}
