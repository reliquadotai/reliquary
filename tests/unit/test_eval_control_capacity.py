"""The control's audit cards per task (``corpus.audit_capacity``): the facts it reads from a served order, its
target from the order record, and how the capacity need combines with the backlog's."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from reliquary.validator.eval_control import (
    combined_executor_target, order_target_tokens_per_minute, task_capacity_facts,
)


@pytest.mark.parametrize("declared, expected", [
    ({"target_validated_tokens_per_minute": 30000}, 30000.0),
    ({"target_validated_tokens_per_minute": 12.5}, 12.5),
    ({"target_validated_tokens_per_minute": 0}, None),
    ({"target_validated_tokens_per_minute": -1}, None),
    ({"target_validated_tokens_per_minute": True}, None),
    ({"target_validated_tokens_per_minute": "1000"}, None),
    ({}, None),
    (None, None),
])
def test_order_target(declared, expected):
    assert order_target_tokens_per_minute(declared) == expected


class _Contracts:
    def pace_facts(self):
        return {"q": 0.4, "supply": 900.0, "remaining_tokens": 1.0, "lag_seconds": None}

    def capacity_facts(self):
        return {"validated_tokens": 5000.0, "produced_tokens": 12000.0}


def _served(auction):
    job = SimpleNamespace(checkpoint_repo="acme/m", checkpoint_revision="r" * 40)
    return SimpleNamespace(job=job, auction=auction, audit_executors=2, target_tokens_per_minute=6000.0,
                           auditor=SimpleNamespace(audit_share=lambda: 0.7))


def test_facts_of_a_contract_order():
    facts = task_capacity_facts("order-gen-1", _served(_Contracts()))
    assert facts.model == "acme/m@" + "r" * 40 and facts.cap == 2 and facts.target_per_minute == 6000.0
    # The auditor's measured share (probation, slow hotkeys) over the contracts' prior.
    assert facts.q == pytest.approx(0.7)
    assert facts.supply_tps == 900.0 and facts.validated_tokens == 5000.0 and facts.produced_tokens == 12000.0


def test_no_facts_without_contracts():
    assert task_capacity_facts("j", _served(None)) is None
    assert task_capacity_facts("j", _served(SimpleNamespace())) is None
    assert task_capacity_facts("j", SimpleNamespace(job=None, auction=_Contracts())) is None


@pytest.mark.parametrize("backlog, capacity, expected", [
    (None, None, None), (None, 2, 2), (1, None, 1), (1, 3, 3), (2, 1, 2), (0, 1, 1), (0, None, 0),
])
def test_combined_target(backlog, capacity, expected):
    assert combined_executor_target(backlog, capacity) == expected


def test_a_complete_order_is_marked_complete():
    facts = task_capacity_facts("order-gen-1", _served(_Contracts()), complete=True)
    assert facts.complete is True
    assert task_capacity_facts("order-gen-1", _served(_Contracts())).complete is False


def test_an_orders_own_cards_are_its_cap_times_a_cards_capacity():
    from reliquary.validator.eval_control import own_cards_audit

    speeds = {("m", "r"): 6800.0}
    dispatcher = SimpleNamespace(audit_speed=lambda model: speeds.get(model))
    assert own_cards_audit(dispatcher, ("m", "r"), 1) == (6800.0, None)
    assert own_cards_audit(dispatcher, ("m", "r"), 3) == (3 * 6800.0, None)
    assert own_cards_audit(dispatcher, ("m", "r"), 0) == (6800.0, None)        # at least one card
    assert own_cards_audit(dispatcher, ("x", "r"), 2) is None                  # no speed known: no signal
