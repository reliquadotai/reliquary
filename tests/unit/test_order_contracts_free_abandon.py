"""The first abandon of a coldkey in a rolling week owes no replacement debt (orders only)."""
from __future__ import annotations

import pytest

from tests.unit.contract_helpers import close_window, make_contracts, share
from tests.unit.test_order_contracts_exits import EMISSION, V, _announce, _keep_up, _resolve
from reliquary.corpus.miner_standing import FREE_ABANDON_SECONDS, Standing
from reliquary.corpus.order_contracts import DISAPPEAR_SECONDS

DAY = 86400.0
GAP = (share(0.3) - share(0.1)) * V             # the replacement debt of a 6-slot leaver


def _setup(kind="order", clock=None, standing=None, job="job"):
    """A (coldkey X) holds 6 slots at 0.1; B (another coldkey) waits at 0.3."""
    c, clock, standing, _ = make_contracts(
        slots=6, kind=kind, clock=clock, standing=standing, job_id=job, market=job,
        held_of=lambda h: 1.0, remaining_tokens=lambda: V, coldkey_of=lambda h: "X" if h == "A" else h)
    c.post_ask("A", 0.1, 6)
    c.post_ask("B", 0.3, 6)
    close_window(c, clock)
    return c, clock, standing


@pytest.fixture
def waived_log(monkeypatch):
    """The text logged by the contracts module (its logger may not propagate to the root)."""
    from reliquary.corpus import order_contracts
    lines: list[str] = []
    monkeypatch.setattr(order_contracts.logger, "info", lambda msg, *a, **k: lines.append(msg % a))
    return lines


def _abandon(c, clock):
    _announce(c, clock, "A")
    _resolve(c, clock)
    return c.debt_alpha("A") / EMISSION


def test_first_abandon_of_the_week_owes_nothing(waived_log):
    c, clock, _ = _setup()
    assert _abandon(c, clock) == 0
    assert any(line.startswith("contracts claim waived") for line in waived_log)


def test_second_abandon_within_seven_days_is_charged():
    c, clock, standing = _setup(job="one")
    assert _abandon(c, clock) == 0
    clock.now += 6 * DAY
    c2, _, _ = _setup(clock=clock, standing=standing, job="two")
    assert _abandon(c2, clock) > GAP / 2


def test_abandon_after_seven_days_is_free_again():
    c, clock, standing = _setup(job="one")
    assert _abandon(c, clock) == 0
    clock.now += FREE_ABANDON_SECONDS
    c2, _, _ = _setup(clock=clock, standing=standing, job="two")
    assert _abandon(c2, clock) == 0


def test_zero_debt_claim_does_not_use_the_free_abandon():
    c, clock, standing, _ = make_contracts(
        slots=6, held_of=lambda h: 0.0, remaining_tokens=lambda: V, coldkey_of=lambda h: "X")
    c.post_ask("A", 0.1, 6)
    c.post_ask("B", 0.3, 6)
    close_window(c, clock)
    assert _abandon(c, clock) == 0              # the leaver held nothing: the debt is capped to 0
    assert standing.take_free_abandon("coldkey:X", clock.now) is True


def test_rl_claims_never_waived():
    c, clock, standing = _setup(kind="rl")
    assert _abandon(c, clock) > 0
    assert standing.take_free_abandon("coldkey:X", clock.now) is True


def test_reliability_still_drops_on_a_waived_abandon(waived_log):
    c, clock, standing = _setup()
    _keep_up(c, clock, 600)
    clock.now += DISAPPEAR_SECONDS                  # its deliveries leave the window: two lapses now outnumber them
    for _ in range(2):
        c.lease_ended("A", share(0.1), 1.0)
    c.tick()
    _resolve(c, clock)
    assert any(line.startswith("contracts claim waived") for line in waived_log)
    assert standing.reliability("coldkey:X") < 0.8


def test_a_failing_standing_never_waives_or_breaks_resolution(monkeypatch):
    c, clock, standing = _setup()

    def boom(*a, **k):
        raise OSError("disk")
    monkeypatch.setattr(standing, "take_free_abandon", boom)
    assert _abandon(c, clock) > GAP / 2


def test_take_free_abandon_window_and_pruning():
    s = Standing(None)
    assert s.take_free_abandon("X", 1000.0) is True
    assert s.take_free_abandon("X", 1000.0 + FREE_ABANDON_SECONDS - 1) is False
    assert s.take_free_abandon("X", 1000.0 + FREE_ABANDON_SECONDS) is True
    assert s._data["free_abandons"]["X"] == [[1000.0 + FREE_ABANDON_SECONDS, None]]


def test_take_free_abandon_again_for_the_same_claim_is_still_free():
    # A claim resolved again (its save failed) is the abandon already waived, not a second one.
    s = Standing(None)
    assert s.take_free_abandon("X", 1000.0, "c1") is True
    assert s.take_free_abandon("X", 1000.0, "c1") is True
    assert s.take_free_abandon("X", 1001.0, "c2") is False
    assert s._data["free_abandons"]["X"] == [[1000.0, "c1"]]


def test_two_claims_of_one_coldkey_at_the_same_instant_waive_only_the_first():
    s = Standing(None)
    assert s.take_free_abandon("X", 1000.0, "c1") is True
    assert s.take_free_abandon("X", 1000.0, "c2") is False
    assert s.take_free_abandon("X", 1000.0) is False


def test_an_old_standing_file_with_bare_times_still_counts(tmp_path):
    import json

    path = tmp_path / "standing.json"
    s = Standing(path)
    s.take_free_abandon("Y", 0.0)
    data = json.loads(path.read_text())
    data["free_abandons"] = {"X": [1000.0]}
    path.write_text(json.dumps(data))
    old = Standing(path)
    assert old.take_free_abandon("X", 1000.0, "c1") is False
    assert old.take_free_abandon("X", 1000.0 + FREE_ABANDON_SECONDS, "c1") is True
