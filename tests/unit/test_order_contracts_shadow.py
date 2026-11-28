"""Shadow selection on auction orders: one INFO line from the live offers, nothing else changes."""
from __future__ import annotations

import logging

from reliquary.corpus import order_contracts as oc
from reliquary.corpus.miner_standing import Standing
from reliquary.corpus.token_auction import AuctionParams, TokenAuction

EMISSION = 100.0


def _auction():
    now = [1000.0]
    params = AuctionParams(ceiling=0.5 / 1e6 / EMISSION, miner_alpha_per_period=EMISSION, initial_leases=4)
    auction = TokenAuction(params, job_id="job-1", clock=lambda: now[0])
    for hotkey, price in (("A", 0.2), ("B", 0.3)):
        assert auction.post_ask(hotkey, price, 2) is None
    return auction


def _run(auction):
    oc.log_shadow_selection(auction, job_id="job-1", market="m|turn", standing=Standing(None), coldkey_of=None,
                            order_q=1.0, audit_cost=0.0)


def test_shadow_logs_selection_and_changes_nothing(caplog, monkeypatch):
    plain, shadowed = _auction(), _auction()
    monkeypatch.setenv(oc.SHADOW_ENV, "1")
    with caplog.at_level(logging.INFO, logger=oc.logger.name):
        timer = oc.schedule_shadow(shadowed, job_id="job-1", delay=3600, market="m|turn", standing=Standing(None),
                                   coldkey_of=None, order_q=1.0, audit_cost=0.0)
        timer.cancel()
        _run(shadowed)
    lines = [r.getMessage() for r in caplog.records if "contract shadow" in r.getMessage()]
    assert len(lines) == 1
    assert lines[0].startswith("contract shadow job=job-1 contracted=2 waitlist=0 median_price=")
    assert shadowed.snapshot()["offers"] == plain.snapshot()["offers"]
    assert shadowed.admit("A") == plain.admit("A")
    assert shadowed.admit("B") == plain.admit("B")


def test_shadow_off_schedules_nothing(monkeypatch):
    monkeypatch.delenv(oc.SHADOW_ENV, raising=False)
    assert oc.schedule_shadow(_auction(), job_id="j", delay=1) is None


def test_shadow_swallows_errors(caplog):
    with caplog.at_level(logging.INFO, logger=oc.logger.name):
        oc.log_shadow_selection(object(), job_id="j", market="m", standing=Standing(None), coldkey_of=None,
                                order_q=1.0, audit_cost=0.0)
    assert "contract shadow failed" in caplog.text
