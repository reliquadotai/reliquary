"""A contract order's record is sampled at its own lease's audit share (``lease_q``), frozen when the lease was taken:
its draw, its hold-back and its published draw record use it; a record without one uses the job's q; at q = 1
(an eval order) everything is audited. Audited verdicts feed the coldkey's standing."""

import asyncio

from reliquary.corpus.audit_policy import AuditParams, drawn
from reliquary.corpus.miner_standing import Standing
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


def _leased(seed, lease_q, received_at=T0):
    return {**_rec(seed, received_at=received_at), "lease_q": lease_q}


def test_record_drawn_at_its_own_q():
    # Job q 0.02: at it, three arrivals are a slow hotkey (all audited). Each lease's own q decides instead.
    full = _pick(1, lambda s: not drawn(RAND, s, 0.5))[0]
    hit = _pick(1, lambda s: drawn(RAND, s, 0.5))[0]
    miss = _pick(1, lambda s: not drawn(RAND, s, 0.5), start=1000)[0]
    records = _Records({full: _leased(0, 1.0), hit: _leased(0, 0.5), miss: _leased(0, 0.5)})
    auditor = _judge(records, _States({HK: SAMPLED}), _Clock(T0 + 10), beacon=_Beacon(),
                     params=AuditParams(q=0.02, hold_seconds=HOLD, ban_after_failures=10))
    asyncio.run(auditor.judge_many([full, hit, miss]))
    assert records.verdicts[full]["audited"] is True and "draw" not in records.verdicts[full]
    assert records.verdicts[hit]["audited"] is True
    assert miss not in records.verdicts            # undrawn at 0.5: waits out its hold
    assert auditor._q_of(full) == 1.0 and auditor._q_of(miss) == 0.5


def test_published_draw_states_lease_q():
    hit = _pick(1, lambda s: drawn(RAND, s, 0.5))[0]
    other = _pick(1, lambda s: not drawn(RAND, s, 0.5))[0]
    records = _Records({hit: _leased(0, 0.5), other: _leased(0, 0.5)})
    auditor = _judge(records, _States({HK: SAMPLED}), _Clock(T0 + 10), beacon=_Beacon(),
                     params=AuditParams(q=0.02, hold_seconds=HOLD, ban_after_failures=10))
    asyncio.run(auditor.judge_many([hit, other]))
    draw = records.verdicts[hit]["draw"]
    assert draw["q"] == 0.5 and draw["drawn"] is True
    assert "lease_q" not in records.verdicts[hit]


def test_record_without_lease_q_uses_job_q():
    hit = _pick(1, lambda s: drawn(RAND, s, 0.5))[0]
    miss = _pick(1, lambda s: not drawn(RAND, s, 0.5))[0]
    records = _Records({hit: _rec(0), miss: _rec(0)})
    auditor = _judge(records, _States({HK: SAMPLED}), _Clock(T0 + 10), beacon=_Beacon())
    asyncio.run(auditor.judge_many([hit, miss]))
    assert records.verdicts[hit]["draw"]["q"] == 0.5
    assert miss not in records.verdicts
    assert auditor._q_of(miss) == 0.5 and auditor._q_of("f" * 64) == 0.5
    assert auditor._sampled() is True


def test_eval_order_audits_everything():
    ids = _pick(3, lambda s: not drawn(RAND, s, 0.5))
    records = _Records({sid: _leased(0, 0.5) for sid in ids})
    beacon = _Beacon()
    auditor = _judge(records, _States({HK: SAMPLED}), _Clock(T0 + 10), beacon=beacon, params=AuditParams())
    asyncio.run(auditor.judge_many(ids))
    assert all(records.verdicts[sid]["audited"] is True and "draw" not in records.verdicts[sid] for sid in ids)
    assert beacon.calls == [] and auditor._sampled() is False
    assert all(auditor._q_of(sid) == 1.0 for sid in ids)


def test_hold_back_uses_lease_q():
    # Two undrawn arrivals: enough at the job's q 0.5 (1/q = 2), too few at the lease's 0.25 (1/q = 4).
    ids = _pick(2, lambda s: not drawn(RAND, s, 0.5))
    records = _Records({sid: _leased(0, 0.25) for sid in ids})
    auditor = _judge(records, _States({HK: SAMPLED}), _Clock(T0 + 10), beacon=_Beacon())
    asyncio.run(auditor.judge_many(ids))
    assert all(records.verdicts[sid]["audited"] is True for sid in ids)
    assert auditor.audit_reasons["slow_arrivals"] == 2
    # The same arrivals without a lease q wait out their hold.
    plain = _Records({sid: _rec(0) for sid in ids})
    auditor = _judge(plain, _States({HK: SAMPLED}), _Clock(T0 + 10), beacon=_Beacon())
    asyncio.run(auditor.judge_many(ids))
    assert plain.verdicts == {}
    assert auditor.audits_pending() == 2


def test_clean_verdict_feeds_standing():
    sid = _pick(1, lambda s: True)[0]
    records = _Records({sid: _leased(0, 1.0)})
    standing = Standing(None)
    auditor = _judge(records, _States({HK: SAMPLED}), _Clock(T0 + 10), beacon=_Beacon(), standing=standing)
    asyncio.run(auditor.judge_many([sid]))
    assert records.verdicts[sid]["passed"] is True
    tokens = records.verdicts[sid]["token_count"]
    assert standing._read()["ops"][f"hotkey:{HK}"]["clean"] == tokens
    # Judged again (a repeat): counted once.
    asyncio.run(auditor.judge_many([sid]))
    assert standing._read()["ops"][f"hotkey:{HK}"]["clean"] == tokens


def test_confirmed_failure_resets_standing():
    good, bad = _pick(2, lambda s: True)
    # Seed 1's proofs come from another model: the audit fails.
    records = _Records({good: _leased(0, 1.0), bad: _leased(1, 1.0, received_at=T0 + 1)})
    standing = Standing(None)
    auditor = _judge(records, _States({HK: SAMPLED}), _Clock(T0 + 10), beacon=_Beacon(), standing=standing)
    asyncio.run(auditor.judge_many([good]))
    assert standing._read()["ops"][f"hotkey:{HK}"]["clean"] > 0
    asyncio.run(auditor.judge_many([bad]))
    assert records.verdicts[bad]["passed"] is False
    assert standing._read()["ops"][f"hotkey:{HK}"]["clean"] == 0.0


def test_only_a_contract_order_feeds_the_shared_standing():
    from types import SimpleNamespace

    from reliquary.corpus.miner_standing import shared_standing
    from reliquary.validator.eval_control import _contract_standing

    assert _contract_standing(SimpleNamespace(params={"pricing": "contract"})) is shared_standing()
    assert _contract_standing(SimpleNamespace(params={"pricing": "auction"})) is None
    assert _contract_standing(SimpleNamespace(params={})) is None


def test_a_contract_orders_outstanding_debts_come_from_its_contracts_or_their_state_file(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from reliquary.corpus.token_auction import STATE_DIR_ENV
    from reliquary.validator.eval_control import _contract_outstanding
    from tests.unit.contract_helpers import close_window, make_contracts, share

    monkeypatch.setenv(STATE_DIR_ENV, str(tmp_path))
    entry = SimpleNamespace(params={"pricing": "contract", "max_price_per_token": 1e-9,
                                    "max_price_miner_alpha_per_period": 100.0})
    assert _contract_outstanding(SimpleNamespace(), SimpleNamespace(params={}), "j", None) is None
    contracts, clock, _, _ = make_contracts(slots=4, job_id="j", state_path=tmp_path / "j.json")
    contracts.post_ask("A", 0.1, 4)
    close_window(contracts, clock)
    contracts.lease_ended("A", share(0.1), 1.0)
    owed = contracts.outstanding_debts_by_coldkey()
    assert owed["hotkey:A"]["contracts"] == ["j:A:0"]
    # The judge retains the saved state's time rather than dating an older balance again.
    live, observed_at = _contract_outstanding(SimpleNamespace(auction=contracts), entry, "j", None)()
    saved, saved_at = _contract_outstanding(SimpleNamespace(), entry, "j", None)()
    assert live == saved == owed
    assert saved_at == (tmp_path / "j.json").stat().st_mtime
    assert saved_at <= observed_at
