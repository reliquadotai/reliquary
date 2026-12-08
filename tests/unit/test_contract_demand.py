import sqlite3

import pytest

from reliquary.corpus.contract_demand import (
    QUEUE_MAX_CARD_SECONDS, Limiter, OrderDemand, RlDemand, rl_trainer_waiting,
)


class Clock:
    now = 1_000_000.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return Clock()


def _order(clock, a=lambda: (1000.0, 0.9), backlog=lambda: 600_000.0, **kw):
    return OrderDemand(audit=a, backlog_tokens=backlog, q_avg=lambda: 0.5, slot_rate=lambda: 100.0,
                       clock=clock, **kw)


def test_limiter_dead_band_and_step(clock):
    lim = Limiter()
    assert lim.apply(clock(), 100) == 100
    assert lim.apply(clock(), 108) == 100
    assert lim.apply(clock(), 200) == 110
    assert lim.apply(clock(), 200) == 110
    clock.now += 300
    assert lim.apply(clock(), 200) == 121


def test_limiter_goes_down_symmetrically(clock):
    lim = Limiter()
    lim.apply(clock(), 100)
    assert lim.apply(clock(), 10) == 90
    clock.now += 300
    assert lim.apply(clock(), 10) == 81


def test_no_signal_until_audit_and_slot_rate(clock):
    assert _order(clock, a=lambda: None).needed_slots(clock()) is None
    d = OrderDemand(audit=lambda: (1000.0, 1.0), backlog_tokens=lambda: 0.0, q_avg=lambda: 1.0,
                    slot_rate=lambda: None, clock=clock)
    assert d.needed_slots(clock()) is None


def test_steady_state_rate(clock):
    # queue at target: rate = A / q = 2000 tok/s -> 20 slots
    assert _order(clock).needed_slots(clock()) == 20


def test_short_audit_stall_does_not_move_slots(clock):
    box = [(1000.0, 0.9)]
    d = _order(clock, a=lambda: box[0])
    first = d.needed_slots(clock())
    box[0] = (0.0, 0.0)
    for _ in range(2):
        clock.now += 30
        assert d.needed_slots(clock()) == first


def test_audit_none_keeps_previous_average(clock):
    box = [(1000.0, 0.9)]
    d = _order(clock, a=lambda: box[0])
    first = d.needed_slots(clock())
    box[0] = None
    clock.now += 600
    assert d.needed_slots(clock()) == first


def test_full_queue_drains(clock):
    full = _order(clock, backlog=lambda: QUEUE_MAX_CARD_SECONDS * 1000.0 * 5)
    assert full.needed_slots(clock()) < 20


def test_market_share_caps_rate(clock):
    assert _order(clock, market_share=lambda: 500.0).needed_slots(clock()) == 5


def test_waiting_since_needed_exceeds_committed(clock):
    d = _order(clock)
    d.note_committed(20)
    d.needed_slots(clock())
    assert d.waiting_seconds(clock()) == 0
    d.note_committed(10)
    clock.now += 40
    assert d.waiting_seconds(clock()) == 40
    d.note_committed(20)
    assert d.waiting_seconds(clock()) == 0


def test_rl_demand_follows_budget_and_trainer_wait(tmp_path, clock):
    db = tmp_path / "book.sqlite"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE rl_trainer_waits(start REAL NOT NULL, end REAL, polled REAL)")
    con.execute("INSERT INTO rl_trainer_waits VALUES (?, ?, NULL)", (clock() - 900, clock() - 800))
    con.execute("INSERT INTO rl_trainer_waits VALUES (?, NULL, NULL)", (clock() - 400, ))
    con.commit()
    con.close()
    budget = [50]
    d = RlDemand(budget=lambda: budget[0], trainer_waiting=rl_trainer_waiting(db, clock))
    assert d.needed_slots(clock()) == 50
    assert d.waiting_seconds(clock()) == 400
    budget[0] = 80
    assert d.needed_slots(clock()) == 55


def test_trainer_waiting_missing_table_or_file_is_zero(tmp_path, clock):
    assert rl_trainer_waiting(tmp_path / "none.sqlite", clock)() == 0
    db = tmp_path / "b.sqlite"
    sqlite3.connect(db).close()
    assert rl_trainer_waiting(db, clock)() == 0


def test_a_share_that_does_not_cap_is_still_reported(clock):
    """An order sized on its own cards reports to its market's pace (the merit orders on the card share by it) but
    is not capped by its share there (2026-12-08: a 27B order held to ~500 slots by an eval with no miners)."""
    asked = []

    def share():
        asked.append(1)
        return 500.0

    d = _order(clock, market_share=share, share_caps=False)
    assert d.needed_slots(clock()) == 20 and asked
