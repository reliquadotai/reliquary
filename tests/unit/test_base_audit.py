"""A base job's audit (docs/design/2026-11-29-base-task-design.md sections 7-9): its records are sampled at their
coldkey's share (``lease_q``), and its clean audited tokens feed only ``Standing.audited``."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

from reliquary.corpus.audit_policy import AuditParams, drawn
from reliquary.corpus.miner_standing import Q_MIN, Standing, shared_standing
from reliquary.corpus.token_auction import Terms
from tests.unit.contract_helpers import make_base_order
from tests.unit.test_corpus_auditor import _Records
from tests.unit.test_corpus_judge import HK, HOLD, RAND, SAMPLED, T0, _Beacon, _Clock, _judge, _rec, _States


def _pick(n, pred, start=0):
    found, i = [], start
    while len(found) < n:
        sid = f"{i:064x}"
        if pred(sid):
            found.append(sid)
        i += 1
    return found


def _sampling():
    return AuditParams(q=Q_MIN, hold_seconds=HOLD, ban_after_failures=10)


def test_base_order_q_floor():
    from reliquary.validator.eval_control import _base_order_q

    assert _base_order_q({"pricing": "base"}) == Q_MIN
    assert _base_order_q(None) == Q_MIN
    assert _base_order_q({"pricing": "base", "audit_q": 0.001}) == Q_MIN
    assert _base_order_q({"pricing": "base", "audit_q": 0.1}) == 0.1


def test_base_job_audits_into_the_shared_standing_but_lists_no_debts():
    from reliquary.validator.eval_control import _audited_standing, _contract_outstanding, _contract_standing

    base = SimpleNamespace(params={"pricing": "base", "cap": 0.0})
    assert _audited_standing(base) is shared_standing()
    assert _audited_standing(SimpleNamespace(params={"pricing": "contract"})) is shared_standing()
    assert _audited_standing(SimpleNamespace(params={"pricing": "auction"})) is None
    assert _audited_standing(SimpleNamespace(params={})) is None
    # Nothing committed: no contract standing, no debts.
    assert _contract_standing(base) is None
    assert _contract_outstanding(SimpleNamespace(), base, "j", None) is None


def test_base_records_sampled_at_lease_q():
    from reliquary.validator.eval_control import _base_order_q

    order, clock, standing, _ = make_base_order(order_q=_base_order_q({"pricing": "base"}),
                                                coldkey_of=lambda h: "ck")
    new = order.admit(HK)
    assert isinstance(new, Terms) and new.price == 0.0 and new.q == 1.0     # a new coldkey: every record
    order.unreserve(new)
    standing.audited("coldkey:ck", 1e9, clean=True)
    trusted = order.admit(HK)
    assert isinstance(trusted, Terms) and trusted.q == Q_MIN                 # trusted: down to the floor
    order.unreserve(trusted)

    # The auditor draws each record at its lease's q, whatever the job's (Q_MIN here).
    floor = _pick(1, lambda s: True, start=2000)[0]
    records = _Records({floor: {**_rec(0), "lease_q": trusted.q}})
    assert _judge(records, _States({HK: SAMPLED}), clock, beacon=_Beacon(), params=_sampling())._q_of(floor) == Q_MIN
    # A trusted coldkey on an order whose audit_q is 0.5: its leases carry 0.5, drawn at it.
    order, _, standing, _ = make_base_order(order_q=_base_order_q({"pricing": "base", "audit_q": 0.5}),
                                            coldkey_of=lambda h: "ck")
    standing.audited("coldkey:ck", 1e9, clean=True)
    half = order.admit(HK)
    assert isinstance(half, Terms) and half.q == 0.5
    full = _pick(1, lambda s: not drawn(RAND, s, 0.5))[0]
    hit = _pick(1, lambda s: drawn(RAND, s, 0.5))[0]
    miss = _pick(1, lambda s: not drawn(RAND, s, 0.5), start=1000)[0]
    records = _Records({full: {**_rec(0), "lease_q": new.q}, hit: {**_rec(0), "lease_q": half.q},
                        miss: {**_rec(0), "lease_q": half.q}})
    auditor = _judge(records, _States({HK: SAMPLED}), _Clock(T0 + 10), beacon=_Beacon(), params=_sampling())
    asyncio.run(auditor.judge_many([full, hit, miss]))
    assert records.verdicts[full]["audited"] is True and "draw" not in records.verdicts[full]
    assert records.verdicts[hit]["draw"]["q"] == 0.5 and records.verdicts[hit]["audited"] is True
    assert miss not in records.verdicts                                        # undrawn: waits out its hold


def test_base_audit_feeds_clean_tokens_only():
    from reliquary.validator.eval_control import _base_order_q

    clock = _Clock(T0 + 10)
    standing = Standing(None, clock=clock)
    order_q = _base_order_q({"pricing": "base"})
    op = f"hotkey:{HK}"
    before = (standing.q(op, order_q), standing.reliability(op), standing.cap_slots(op, "m"),
              standing.held("m", op=op), standing.held_by_hotkey(HK))
    sid = _pick(1, lambda s: True)[0]
    records = _Records({sid: {**_rec(0), "lease_q": 1.0}})
    auditor = _judge(records, _States({HK: SAMPLED}), clock, beacon=_Beacon(), params=_sampling(),
                     standing=standing)
    asyncio.run(auditor.judge_many([sid]))
    assert records.verdicts[sid]["passed"] is True
    data = standing._read()
    assert data["ops"][op]["clean"] == records.verdicts[sid]["token_count"]
    assert data["ops"][op]["c"] == 0.0 and data["ops"][op]["d"] == 0.0     # never committed nor delivered
    assert data["peaks"] == {} and data["reserved"] == {} and data["busy"] == {}
    assert standing.q(op, order_q) < before[0]
    assert (standing.reliability(op), standing.cap_slots(op, "m"), standing.held("m", op=op),
            standing.held_by_hotkey(HK)) == before[1:]


def test_base_no_audit_card_charges_nothing():
    # Review Focus 4: the audit card down (no backlog read): pacing at the floor, nothing charged, nothing fed.
    order, clock, standing, book = make_base_order(backlog=lambda: None, initial_leases=64)
    terms = order.admit("A")
    assert isinstance(terms, Terms) and terms.price == 0.0
    assert order.view()["target_leases"] == 1
    assert order.take_debit("A", 123.0) == 0.0 and order.debt_alpha("A") == 0.0
    order.lease_ended("A", terms.price, 0.0)
    order.unreserve(terms)
    assert standing._read()["ops"] == {}                                   # reliability untouched


# -- the order ends with its job -------------------------------------------------


def _routes_with_base(job_id="b"):
    from reliquary.validator.corpus_service import CorpusJobRoutes

    order, *_ = make_base_order()
    return CorpusJobRoutes({job_id: SimpleNamespace(auction=order)}), order


def test_retired_base_job_ends_its_order():
    routes, order = _routes_with_base()
    routes.retire("b")
    assert order.view()["ended"] is True
    assert order.admit("A") == "ended"


def test_removed_base_job_ends_its_order():
    routes, order = _routes_with_base()
    routes.remove("b")
    assert order.view()["ended"] is True


def test_base_order_ends_off_the_event_loop():
    from reliquary.validator import corpus_service

    async def go():
        routes, order = _routes_with_base()
        routes.retire("b")
        await asyncio.gather(*list(corpus_service._ENDING))
        return order

    assert asyncio.run(go()).view()["ended"] is True


def test_finished_and_drained_base_job_ends_its_order():
    from reliquary.validator.corpus_service import end_contracts

    order, *_ = make_base_order()
    end_contracts(SimpleNamespace(auction=order))
    assert order.view()["ended"] is True
    end_contracts(SimpleNamespace(auction=order))                          # twice: harmless


# -- ruling R11: a base task always samples at its leases' q -------------------------


def test_bare_base_entry_gets_the_audit_defaults():
    from reliquary.corpus.base_order import BASE_AUDIT_HOLD_SECONDS, BASE_AUDIT_Q
    from reliquary.shared.task_registry import validate_entry
    from tests.unit.test_base_order import _base_entry

    entry = _base_entry()
    validate_entry(entry)
    assert entry.params["audit_q"] == BASE_AUDIT_Q == Q_MIN
    assert entry.params["audit_hold_seconds"] == BASE_AUDIT_HOLD_SECONDS == 1800.0
    # Declared values stand.
    entry = _base_entry(audit_q=0.1, audit_hold_seconds=600)
    validate_entry(entry)
    assert entry.params["audit_q"] == 0.1 and entry.params["audit_hold_seconds"] == 600


def test_base_entry_refuses_auditing_everything_or_no_hold():
    import pytest

    from reliquary.shared.task_registry import RegistryError, validate_entry
    from tests.unit.test_base_order import _base_entry

    with pytest.raises(RegistryError, match="audit_q < 1"):
        validate_entry(_base_entry(audit_q=1))
    with pytest.raises(RegistryError, match="audit_hold_seconds"):
        validate_entry(_base_entry(audit_q=0.5, audit_hold_seconds=0))
    with pytest.raises(RegistryError, match="audit_hold_seconds"):
        validate_entry(_base_entry(audit_hold_seconds=0))


def test_defaulted_base_entry_samples_at_lease_q():
    from reliquary.shared.task_registry import validate_entry
    from reliquary.validator.eval_control import _base_order_q
    from tests.unit.test_base_order import _base_entry

    entry = _base_entry()
    validate_entry(entry)
    params = AuditParams.from_params(entry.params)
    assert params.q == Q_MIN
    order, _, standing, _ = make_base_order(order_q=_base_order_q(entry.params), coldkey_of=lambda h: "ck")
    new = order.admit(HK)
    order.unreserve(new)
    standing.audited("coldkey:ck", 1e9, clean=True)
    trusted = order.admit(HK)
    assert new.q == 1.0 and trusted.q == Q_MIN
    # Enough arrivals at Q_MIN (1/q = 50) that the draw decides, not the slow-arrivals rule.
    fresh = _pick(1, lambda s: not drawn(RAND, s, Q_MIN), start=10_000)[0]
    sids = _pick(60, lambda s: True)
    records = _Records({fresh: {**_rec(0), "lease_q": new.q},
                        **{sid: {**_rec(0), "lease_q": trusted.q} for sid in sids}})
    auditor = _judge(records, _States({HK: SAMPLED}), _Clock(T0 + 10), beacon=_Beacon(),
                     params=params)
    asyncio.run(auditor.judge_many([fresh, *sids]))
    assert records.verdicts[fresh]["audited"] is True and "draw" not in records.verdicts[fresh]
    hits = [sid for sid in sids if drawn(RAND, sid, Q_MIN)]
    assert hits and all(records.verdicts[sid]["draw"]["q"] == Q_MIN for sid in hits)
    assert all(sid not in records.verdicts for sid in sids if sid not in hits)   # undrawn: wait out the hold
