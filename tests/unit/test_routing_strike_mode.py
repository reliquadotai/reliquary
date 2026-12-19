import asyncio
import logging

import pytest

from reliquary.moe.windows import GroupWindows
from reliquary.base_market.runtime import CURRENT_ORDER
from tests.unit.test_base_market_runtime import _pay_recorder, _replay_market


def _fail_group(m):
    """Sixteen sequences over the threshold: a failing window."""
    verdicts = [m.on_routing_stats("5X", f"j{i}", 0, 1000, 1000 * 40, None) for i in range(16)]
    assert verdicts == [None] * 16


def test_enforce_is_the_default_and_a_failing_window_strikes(tmp_path, monkeypatch):
    monkeypatch.delenv("RELIQUARY_ROUTING_STRIKES", raising=False)
    struck = []
    m = _replay_market(tmp_path, _pay_recorder(struck))
    _fail_group(m)
    asyncio.run(m.strike_pending())
    assert [hk for hk, _ in struck] == ["5X"]
    assert m.signals()["routing_strikes_observed"] == 0


def test_observe_logs_and_counts_but_does_not_strike(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("RELIQUARY_ROUTING_STRIKES", "observe")
    struck = []
    with caplog.at_level(logging.INFO):
        m = _replay_market(tmp_path, _pay_recorder(struck))
        m.admission.trust.verified("5X")
        before = m.admission.trust.allowance("5X", 1e9)
        _fail_group(m)
        m.misses.queue_strike("5X", m.family.id, "f-1")
        asyncio.run(m.strike_pending())
    text = caplog.text
    assert "routing strikes: observe" in text
    assert any(r.levelno == logging.WARNING and "5X" in r.getMessage() and "allowance" in r.getMessage()
               for r in caplog.records)
    assert "routing strike observed" in text
    assert struck == [], "no strike reaches the pay path"
    assert m.admission.trust.allowance("5X", 1e9) == before
    assert list(m.groups.strikes()) == [] and list(m.misses.strikes()) == []
    assert m.signals()["routing_strikes_observed"] == 2


def test_observe_still_charges_the_draw_judgment(tmp_path, monkeypatch):
    monkeypatch.setenv("RELIQUARY_ROUTING_STRIKES", "observe")
    struck = []
    m = _replay_market(tmp_path, _pay_recorder(struck))
    m.ledger.intake = lambda rows, **kw: ({"paid": 0}, ["5X"])      # the ledger's draw verdicts earn a strike
    token = CURRENT_ORDER.set("o1")
    try:
        asyncio.run(m.on_verdicts([]))
    finally:
        CURRENT_ORDER.reset(token)
    assert struck == [("5X", None)]


def test_a_bad_mode_is_refused(monkeypatch):
    from reliquary.tinker_market.__main__ import routing_strike_mode

    monkeypatch.setenv("RELIQUARY_ROUTING_STRIKES", "maybe")
    with pytest.raises(ValueError):
        routing_strike_mode()


def test_observed_survives_reopen(tmp_path):
    g = GroupWindows(tmp_path / "g.sqlite3", size=2, threshold=0.001)
    g.queue_strike("5X", "b", "f" * 64)
    g.observe("f" * 64)
    g.observe("f" * 64)
    assert GroupWindows(tmp_path / "g.sqlite3", size=2, threshold=0.001).observed() == 1
