"""Published per-base signals and the intake quote (LoRA market phase 1)."""
from __future__ import annotations

import pytest

from tests.unit.test_base_market_runtime import SEQ, _client, _gw, _job, _market, _miner, _task  # noqa: F401


def test_signals_shape_and_class_split(tmp_path):
    m = _market(tmp_path, {"o1": _task("o1")})
    c = _client(m)
    c.post("/rl/trainer/tinker/jobs", json=_job("a"), headers=_gw("o1"))
    s = c.get("/rl/market").json()
    assert set(s) >= {"queued_units", "committed", "fleet_units_s", "cutoff_usd_per_munits",
                      "ceiling_usd_per_munits", "probation_open"}
    assert s["queued_units"]["pressed"] == pytest.approx(4 + 2 * 0.1) and s["queued_units"]["elastic"] == 0
    assert s["committed"]["o1"]["remaining_units"] > 0 and s["ceiling_usd_per_munits"] == 0.50


def test_quote_counts_same_and_higher_class_only(tmp_path):
    m = _market(tmp_path, {"o1": _task("o1"), "o2": _task("o2")})
    m._fleet = lambda: 10.0
    paces = m.paces()
    pressed_total = sum(p.remaining_units for p in paces.values())
    assert m.quote(100.0, "pressed") == pytest.approx((pressed_total + 100.0) / 10.0)
    assert m.quote(100.0, "background") >= m.quote(100.0, "pressed")


def test_quote_with_empty_fleet_is_finite(tmp_path):
    m = _market(tmp_path, {"o1": _task("o1")})
    assert m.quote(1e6, "elastic") < float("inf")


def test_quote_route_needs_the_orders_bearer(tmp_path):
    c = _client(_market(tmp_path, {"o1": _task("o1")}))
    assert c.get("/rl/trainer/tinker/quote?units=10&job_class=pressed", headers=_gw("o1")).json()["eta_s"] >= 0
    bad = {"Authorization": "Bearer nope", "x-forwarded-prefix": "/rl/o1"}
    assert c.get("/rl/trainer/tinker/quote?units=10&job_class=pressed", headers=bad).status_code == 401


class _Backlog:
    def __init__(self, units=0.0, oldest_s=0.0):
        self.units, self.oldest_s = units, oldest_s

    def backlog(self):
        return {"items": 1, "units": self.units, "oldest_s": self.oldest_s}


def test_cards_target_floor_and_late_backlog(tmp_path):
    m = _market(tmp_path, {"o1": _task("o1")})
    assert m.signals()["audit_cards_target"] == 0           # RL only: verified in training
    m.orders["o1"].kind = "order"                            # an eval, batch or agentic order
    m.audit = _Backlog(units=0.0)
    d = m._audit_demand()
    assert d["audit_cards_target"] == d["audit_cards_wanted"] == 1 and d["audit_cards_release"] == []
    m.audit = _Backlog(units=600 * 40_000 * 2.5, oldest_s=10.0)          # a spike: waits for a sustained need
    assert m._audit_demand()["audit_cards_target"] == 1
    m.audit = _Backlog(units=600 * 40_000 * 2.5, oldest_s=301.0)         # late: added at once, two at most
    d = m._audit_demand()
    assert d["audit_cards_target"] == 3 and d["audit_backlog_units"] == 600 * 40_000 * 2.5


def test_a_stopped_order_asks_for_no_card(tmp_path):
    m = _market(tmp_path, {"o1": _task("o1"), "o2": _task("o2")})
    m.audit = _Backlog(units=0.0)
    for o in m.orders.values():
        o.kind, o.stopped_at = "order", 1.0                  # ended: it stays in the registry
    assert m._audit_demand()["audit_cards_target"] == 0
    m.orders["o2"].stopped_at, m.orders["o2"].background = None, True
    assert m._audit_demand()["audit_cards_target"] == 0      # the base task: only what it leaves to audit
    m.orders["o2"].background = False
    assert m._audit_demand()["audit_cards_target"] == 1


def test_the_audit_pool_survives_a_market_restart(tmp_path):
    m = _market(tmp_path, {"o1": _task("o1")})
    m.audit_pool.seen("c1")
    m.audit_pool.target = 3
    m.save()
    again = _market(tmp_path, {"o1": _task("o1")})
    assert again.audit_pool.target == 3 and again.audit_pool.live() == ["c1"]


def test_probation_closes_when_audit_late(tmp_path):
    m = _market(tmp_path, {"o1": _task("o1")})
    m.audit = _Backlog(oldest_s=10.0)
    assert m.admission.post("new1", 0.1) is None
    m.audit = _Backlog(oldest_s=301.0)
    assert m.admission.view()["probation_open"] is True, "at most PROBATION_VIEW_S old"
    m._probation_seen = None
    assert m._audit_demand()["probation_open"] is False and m.admission.view()["probation_open"] is False
    assert m.admission.post("new2", 0.1) == "probation_full"
    assert m.admission.post("new1", 0.1) is None             # a live offer is not a first offer
