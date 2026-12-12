from dataclasses import replace
from datetime import date

import pytest

from reliquary.ledger.obligations import Obligation
from reliquary.ledger.plan_check import Plan
from scripts.owner_network_settlements import summary


def test_settlement_units_and_rail_are_independent():
    sample = Obligation(obligation_id="due", task_id="task", job_id=None, work_period=8, entry_period=8,
                        part=0, origin_entry=8, hotkey="miner", unit_type="output_tokens", units=89,
                        pool_share=1, alpha_per_share=1, rate_source="frozen", amount_rao=2**62+1, capped=None,
                        work_day=date(2026, 1, 1), period_end=1, earned_at=1, due_at=2, earn_at=1)
    entries = [sample, replace(sample, obligation_id="paid", unit_type="rl_rollouts", units=None),
               replace(sample, obligation_id="held", task_id="contract"),
               replace(sample, obligation_id="early", due_at=1000000),
               replace(sample, obligation_id="native", archived_rail="native"),
               replace(sample, obligation_id="before", work_period=2)]
    plan = Plan({o.obligation_id: o for o in entries}, {"task": 8, "contract": 0}, {}, None, 10, 10000,
                contract_holds={"contract": "waiting"}, paid={"paid": "finalized"})
    data = summary(plan)
    assert data["due"] == dict(amountRao=str(sample.amount_rao), measuredTokens="89", obligations=1,
                               missingTokenCounts=0)
    assert data["paid"]["amountRao"] == str(sample.amount_rao)
    assert data["paid"]["missingTokenCounts"] == 1
    assert data["held"]["obligations"] == 2
    assert data["observedAt"] == 10000000
    with pytest.raises(ValueError):
        summary(replace(plan, alerts=["inconsistent receipts"]))
