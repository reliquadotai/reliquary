"""USD offers and merit admission on the per-base market (LoRA market phase 1)."""
from __future__ import annotations

import json

import pytest

from reliquary.base_market.admission import Admission
from reliquary.base_market.trust import TrustRamp


class Clock:
    def __init__(self, t=10_000.0):
        self.t = t

    def __call__(self):
        return self.t


def _adm(reliability=None, ceiling=0.50, start=1000.0, **kw):
    clock = Clock()
    rel = reliability or (lambda hk: 1.0)
    return Admission(ceiling_usd=ceiling, reliability=rel, trust=TrustRamp(start_units=start), clock=clock,
                     **kw), clock


def test_over_ceiling_refused():
    a, _ = _adm()
    assert a.post("x", 0.60) == "over_ceiling"
    assert a.offer_of("x") is None


def test_cheapest_admitted_until_demand_plus_margin():
    a, _ = _adm()
    for hk, p in (("a", 0.10), ("b", 0.20), ("c", 0.30)):
        a.post(hk, p)
    a.tick(demand_units_s=100.0, measured_units_s={"a": 60.0, "b": 60.0, "c": 60.0}, inflight={})
    assert a.allowance("a") > 0 and a.allowance("b") > 0 and a.allowance("c") == 0


def test_reliability_reorders_offers():
    a, _ = _adm(reliability=lambda hk: {"a": 0.0, "b": 1.0}[hk])
    a.post("a", 0.10)                                  # adjusted 0.20
    a.post("b", 0.15)                                  # adjusted 0.15
    a.tick(demand_units_s=50.0, measured_units_s={"a": 100.0, "b": 100.0}, inflight={})
    assert a.allowance("b") > 0 and a.allowance("a") == 0


def test_all_admitted_when_demand_exceeds_supply():
    a, _ = _adm()
    for hk, p in (("a", 0.10), ("b", 0.45)):
        a.post(hk, p)
    a.tick(demand_units_s=1e9, measured_units_s={"a": 10.0, "b": 10.0}, inflight={})
    assert a.allowance("a") > 0 and a.allowance("b") > 0


def test_first_are_the_cheapest_offers_that_cover_the_demand_or_everyone_without_one():
    a, _ = _adm()
    assert a.first("none"), "nobody has an offer: nobody waits for one"
    for hk, p in (("a", 0.10), ("same", 0.10), ("new", 0.10), ("dear", 0.20)):
        a.post(hk, p)
        if hk != "new":
            a.trust.verified(hk)
    a.tick(demand_units_s=100.0, measured_units_s={"a": 200.0}, inflight={})
    assert a.view()["admitted"] == 1, "the one posted first covers the demand"
    assert a.first("a") and a.first("same"), "but an offer at the same price comes with it"
    assert not a.first("new"), "nothing it did is verified yet"
    assert not a.first("dear") and not a.first("none")
    a.tick(demand_units_s=0.0, measured_units_s={"a": 200.0}, inflight={})
    assert a.view()["admitted"] == 0
    assert a.first("a") and not a.first("dear") and not a.first("none"), "an order may start before the next tick"
    a.tick(demand_units_s=100.0, measured_units_s={"a": 50.0, "same": 50.0}, inflight={})
    assert a.first("a") and a.first("dear") and not a.first("none"), "the cheapest do not cover the demand alone"


def test_an_offer_with_no_verified_work_does_not_decide_who_is_first():
    """A newcomer's offer covers the demand on paper; the miners with verified work still come before the others."""
    a, _ = _adm()
    a.post("new", 0.05)
    a.post("worker", 0.30)
    a.trust.verified("worker")

    def tick():
        a.tick(demand_units_s=10.0, measured_units_s={"worker": 200.0}, inflight={})

    tick()
    assert a.view()["cutoff_usd_per_munits"] == 0.05, "admitted, and enough alone on paper"
    assert a.view()["first_usd_per_munits"] == 0.30
    assert a.first("worker") and not a.first("new") and not a.first("none")
    b, _ = _adm()
    b.restore(a.snapshot())
    assert b.first("worker") and not b.first("none"), "kept across a restart"
    a.trust.failed("worker")
    tick()
    assert a.first("new") and a.first("none"), "no miner with verified work is left to wait for"


def test_an_offer_that_ran_out_is_not_served_first():
    a, clock = _adm()
    for hk in ("gone", "worker"):
        a.post(hk, 0.10)
        a.trust.verified(hk)
    a.tick(demand_units_s=100.0, measured_units_s={}, inflight={})
    clock.t += a.offer_ttl_s - 60.0
    a.post("worker", 0.10)
    a.tick(demand_units_s=100.0, measured_units_s={}, inflight={})
    assert a.first("gone") and a.first("worker")
    clock.t += 61.0                                    # before the next tick
    assert a.first("worker") and not a.first("gone")


def test_a_silent_miner_does_not_decide_who_is_first():
    a, _ = _adm()
    for hk, usd in (("gone", 0.10), ("worker", 0.30)):
        a.post(hk, usd)
        a.trust.verified(hk)

    def tick(*silent):
        a.tick(demand_units_s=10.0, measured_units_s={"gone": 200.0, "worker": 200.0}, inflight={},
               silent=silent.__contains__)

    tick()
    assert a.view()["first_usd_per_munits"] == 0.10 and not a.first("worker")
    tick("gone")
    assert a.view()["first_usd_per_munits"] == 0.30 and a.first("worker") and not a.first("none")
    tick("gone", "worker")
    assert a.first("none"), "nobody is left to wait for"


def test_last_admitted_kept_by_hysteresis():
    a, _ = _adm()
    for hk, p in (("a", 0.10), ("b", 0.20)):
        a.post(hk, p)
    a.tick(demand_units_s=100.0, measured_units_s={"a": 80.0, "b": 80.0}, inflight={})
    assert a.allowance("b") > 0
    a.tick(demand_units_s=75.0, measured_units_s={"a": 80.0, "b": 80.0}, inflight={})   # a alone: 80 < keep 75 x 1.30
    assert a.allowance("b") > 0
    a.tick(demand_units_s=60.0, measured_units_s={"a": 80.0, "b": 80.0}, inflight={})   # a alone: 80 >= keep 60 x 1.30
    assert a.allowance("b") < 1000.0                    # dropping (bounded), no longer admitted


def test_allowance_drop_is_bounded_per_step():
    a, clock = _adm(start=1000.0)
    a.post("a", 0.10)
    a.post("b", 0.20)
    a.tick(demand_units_s=150.0, measured_units_s={"a": 100.0, "b": 100.0}, inflight={})
    before = a.allowance("b")
    a.tick(demand_units_s=10.0, measured_units_s={"a": 100.0, "b": 100.0}, inflight={})
    assert a.allowance("b") == pytest.approx(before * 0.9)
    a.tick(demand_units_s=10.0, measured_units_s={"a": 100.0, "b": 100.0}, inflight={})
    assert a.allowance("b") == pytest.approx(before * 0.9)        # within the 300 s step
    clock.t += 301
    a.tick(demand_units_s=10.0, measured_units_s={"a": 100.0, "b": 100.0}, inflight={})
    assert a.allowance("b") == pytest.approx(before * 0.81)


def test_new_hotkey_allowance_is_its_trust_start():
    a, _ = _adm(start=1000.0)
    a.post("a", 0.10)
    a.tick(demand_units_s=1e9, measured_units_s={}, inflight={})
    assert a.allowance("a") == 1000.0


def test_reprice_limited_to_once_per_600s():
    a, clock = _adm()
    assert a.post("a", 0.10) is None
    assert a.post("a", 0.20) == "repriced_too_soon"
    assert a.post("a", 0.10) is None                    # same price: a refresh
    clock.t += 601
    assert a.post("a", 0.20) is None and a.offer_of("a") == 0.20


def test_expired_offer_not_admitted():
    a, clock = _adm()
    a.post("a", 0.10)
    clock.t += 3601
    a.tick(demand_units_s=1e9, measured_units_s={"a": 10.0}, inflight={})
    assert a.allowance("a") == 0 and a.offer_of("a") is None


def test_snapshot_restore_keeps_offers_and_allowances():
    a, clock = _adm()
    a.post("a", 0.10)
    a.tick(demand_units_s=1e9, measured_units_s={"a": 10.0}, inflight={})
    b = Admission(ceiling_usd=0.5, reliability=lambda hk: 1.0, trust=TrustRamp(start_units=1000.0), clock=clock)
    b.restore(a.snapshot())
    assert b.offer_of("a") == 0.10 and b.allowance("a") == a.allowance("a")
    older = a.snapshot()
    del older["first_to"]                              # written before some offers were served first
    b.restore(older)
    assert b.offer_of("a") == 0.10 and b.first_to is None


def test_probation_slots_per_coldkey():
    a, clock = _adm(coldkey_of=lambda hk: "ck" if hk.startswith("c") else None)
    for i in range(16):
        assert a.post(f"c{i}", 0.1) is None
    assert a.post("c16", 0.1) == "probation_full"
    assert a.post("other", 0.1) is None                      # no coldkey: its own
    a.tick(1000.0, {}, {})                                   # admitted miners get an allowance: seasoned
    assert a.post("c0", 0.1) is None
    clock.t += a.offer_ttl_s + 1                             # old offers expire; seasoned c0 may return
    assert a.post("c0", 0.1) is None
    assert a.post("c16", 0.1) is None


def test_verified_work_opens_the_first_offer_while_probation_is_closed():
    a, _ = _adm()
    a.probation_open = lambda: False                         # the audit is late
    a.trust.verified("worked")                               # served at the ceiling so far, no offer yet
    assert a.post("worked", 0.1) is None
    assert a.post("new", 0.1) == "probation_full"
    a.trust.verified("refused")
    a.trust.failed("refused")
    assert a.post("refused", 0.1) == "probation_full"
    assert "refused" not in a.trust.snapshot()               # restored under a lower start, it is not proven either
    b, _ = _adm()
    b.restore(saved := json.loads(json.dumps(a.snapshot())))
    assert not b.trust.new("refused") and b.trust.new("new"), "a restart forgives no failure"
    b.restore({k: v for k, v in saved.items() if k != "failed"})     # saved by an older version
    assert b.trust.new("refused")


def test_a_silent_miner_does_not_cover_demand():
    """A cheaper miner gone silent keeps its allowance but no longer keeps a pricier one out."""
    a, _ = _adm()
    for hk, p in (("a", 0.10), ("b", 0.20)):
        a.post(hk, p)
    a.tick(demand_units_s=50.0, measured_units_s={"a": 100.0, "b": 100.0}, inflight={})
    assert a.allowance("a") > 0 and a.allowance("b") == 0
    a.tick(demand_units_s=50.0, measured_units_s={"a": 100.0, "b": 100.0}, inflight={},
           silent=lambda hk: hk == "a")
    assert a.allowance("b") > 0 and a.allowance("a") > 0
    assert a.view()["cutoff_usd_per_munits"] == 0.20
