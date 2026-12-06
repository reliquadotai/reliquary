"""A training order declared on the collector rail: the weights give it none, and the payer pays it at J+2. Only
once the deployment confirms the fleet skips the rail (``RELIQUARY_ADMIN_FLEET_SKIPS_COLLECTOR_RAIL``) and reads RL
orders on it (``RELIQUARY_ADMIN_FLEET_KNOWS_RL_COLLECTOR_RAIL``): the RL acknowledgement adds to the corpus one."""
from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from reliquary.admin import service, training
from reliquary.shared.task_registry import payout_rail, payout_rail_from, validate_entry
from reliquary.validator import corpus_periods as cp
from tests.unit.test_admin_eval_jobs import admin  # noqa: F401
from tests.unit.test_admin_token_ceilings import rates  # noqa: F401
from tests.unit.test_admin_training import _order, on  # noqa: F401
from tests.unit.test_jobs_cli import registry  # noqa: F401

TRAIN, TASK = "/admin/v1/training", "order-train-t1"
LEGACY_DIGEST = "33a31835ba45c4f5eaa0904cd701b016eabd6377351a608f00edd735ce688bb0"
RAIL = {"payout_rail": "collector"}


@pytest.fixture
def fleet(monkeypatch):
    """The deployment's word that every permit validator skips the rail and every registry reader accepts RL
    orders on it."""
    monkeypatch.setenv(service.COLLECTOR_RAIL_ENV, "1")
    monkeypatch.setenv(training.RL_COLLECTOR_RAIL_ENV, "1")


def test_an_order_without_the_field_is_unchanged(on, monkeypatch):  # noqa: F811
    monkeypatch.delenv(training.RL_COLLECTOR_RAIL_ENV, raising=False)
    assert training.order_digest(training.CreateTraining(**_order())) == LEGACY_DIGEST
    assert training.order_digest(training.CreateTraining(**_order(payout_rail=None))) == LEGACY_DIGEST
    created = on("POST", TRAIN, _order())
    assert created.status_code == 201, created.text
    params = on.registry["entries"][TASK].params
    assert "payout_rail" not in params and "payout_rail_from" not in params
    assert params["training_order"]["order_sha256"] == LEGACY_DIGEST
    assert "payout_rail" not in created.json() and "payout_rail" not in on("GET", f"{TRAIN}/{TASK}").json()


def test_an_order_is_declared_on_the_collector_rail_from_the_current_period(on, fleet):  # noqa: F811
    before = cp.period_of(time.time())
    created = on("POST", TRAIN, _order(**RAIL))
    assert created.status_code == 201, created.text
    entry = on.registry["entries"][TASK]
    validate_entry(entry)
    params = entry.params
    assert entry.mechanism == "rl-discovered-price" and params["pricing"] == "auction"
    assert payout_rail(params) == "collector"
    assert before <= payout_rail_from(params) <= cp.period_of(time.time())
    # The rate the payer pays at is frozen with the ceiling, in the same write.
    assert cp.max_price(params) is not None and cp.price_view(params)["miner_alpha_per_period"] is not None
    # The rail is part of the order: its digest is not the native order's.
    assert params["training_order"]["order_sha256"] == training.order_digest(training.CreateTraining(**_order(**RAIL)))
    assert params["training_order"]["order_sha256"] != LEGACY_DIGEST
    for answer in (created.json(), on("GET", f"{TRAIN}/{TASK}").json()):
        assert (answer["payout_rail"], answer["payout_rail_from"]) == ("collector", payout_rail_from(params))


@pytest.mark.parametrize("word", [None, "0", "true", "yes"])
def test_nothing_goes_on_the_collector_rail_until_the_deployment_says_the_fleet_reads_it(
        on, rates, monkeypatch, word):  # noqa: F811
    if word is None:
        monkeypatch.delenv(training.RL_COLLECTOR_RAIL_ENV, raising=False)
    else:
        monkeypatch.setenv(training.RL_COLLECTOR_RAIL_ENV, word)
    # The corpus rail's acknowledgement says nothing about RL orders on the rail.
    monkeypatch.setenv(service.COLLECTOR_RAIL_ENV, "1")
    declared, reads = dict(on.registry["entries"]), rates["reads"]
    refused = on("POST", TRAIN, _order(**RAIL))
    assert refused.status_code == 409 and training.RL_COLLECTOR_RAIL_ENV in refused.text
    assert on.registry["entries"] == declared and rates["reads"] == reads
    assert on("GET", f"{TRAIN}/capabilities").json()["collector_rail"] is False
    assert on("GET", f"{TRAIN}/profiles").json()["capabilities"]["collector_rail"] is False


def test_the_rl_acknowledgement_does_not_replace_the_corpus_one(on, rates, fleet, monkeypatch):  # noqa: F811
    # Without the corpus word, a weight setter that predates the rail could still pay the order through the weights.
    monkeypatch.delenv(service.COLLECTOR_RAIL_ENV)
    declared, reads = dict(on.registry["entries"]), rates["reads"]
    refused = on("POST", TRAIN, _order(**RAIL))
    assert refused.status_code == 409 and service.COLLECTOR_RAIL_ENV in refused.text
    assert on.registry["entries"] == declared and rates["reads"] == reads
    assert on("GET", f"{TRAIN}/capabilities").json()["collector_rail"] is False
    assert on("GET", f"{TRAIN}/profiles").json()["capabilities"]["collector_rail"] is False
    assert training.rl_collector_rail_acknowledged({training.RL_COLLECTOR_RAIL_ENV: "1"}) is False
    assert training.rl_collector_rail_acknowledged({training.RL_COLLECTOR_RAIL_ENV: "1",
                                                    service.COLLECTOR_RAIL_ENV: "1"}) is True


def test_the_capabilities_advertise_the_rail_with_the_acknowledgement(on, fleet):  # noqa: F811
    assert on("GET", f"{TRAIN}/capabilities").json()["collector_rail"] is True
    assert on("GET", f"{TRAIN}/profiles").json()["capabilities"]["collector_rail"] is True


@pytest.mark.parametrize("rail", ["native", "Collector", "", 1])
def test_only_the_collector_is_named(on, fleet, rail):  # noqa: F811
    assert on("POST", TRAIN, _order(payout_rail=rail)).status_code == 422
    assert TASK not in on.registry["entries"]


def test_a_replay_answers_the_stored_task_without_the_acknowledgement(on, fleet, monkeypatch):  # noqa: F811
    assert on("POST", TRAIN, _order(**RAIL)).status_code == 201
    stored = dict(on.registry["entries"][TASK].params)
    monkeypatch.delenv(training.RL_COLLECTOR_RAIL_ENV)
    replay = on("POST", TRAIN, _order(**RAIL))
    assert replay.status_code == 200, replay.text
    assert replay.json()["created"] is False and replay.json()["payout_rail_from"] == stored["payout_rail_from"]
    assert on.registry["entries"][TASK].params == stored


def test_the_same_order_naming_no_rail_answers_its_task_on_the_collector_rail(on, fleet):  # noqa: F811
    # As a corpus order: a replay that names no rail is asked on its task's (it may have been the default's).
    assert on("POST", TRAIN, _order(**RAIL)).status_code == 201
    replay = on("POST", TRAIN, _order())
    assert replay.status_code == 200 and replay.json()["created"] is False, replay.text
    assert payout_rail(on.registry["entries"][TASK].params) == "collector"


# -- the deployment's defaults: RELIQUARY_ADMIN_DEFAULT_PAYOUT_RAIL and RELIQUARY_ORDER_PRICING ---------------------

@pytest.mark.parametrize("pricing, expected", [("contract", "contract"), ("auction", "auction"), (None, "auction")])
def test_an_order_naming_no_rail_goes_on_the_default_collector_rail_and_its_pricing(  # noqa: F811
        on, fleet, monkeypatch, pricing, expected):
    monkeypatch.setenv(service.DEFAULT_RAIL_ENV, "collector")
    if pricing is None:
        monkeypatch.delenv(service.ORDER_PRICING_ENV, raising=False)
    else:
        monkeypatch.setenv(service.ORDER_PRICING_ENV, pricing)
    created = on("POST", TRAIN, _order())
    assert created.status_code == 201, created.text
    params = on.registry["entries"][TASK].params
    assert payout_rail(params) == "collector" and params["pricing"] == expected
    validate_entry(on.registry["entries"][TASK])
    # The order it stored is the one asked on the rail: its replay, with or without the rail, is the same order.
    assert params["training_order"]["order_sha256"] == training.order_digest(
        training.CreateTraining.model_validate(_order(**RAIL)))
    for replay in (_order(), _order(**RAIL)):
        again = on("POST", TRAIN, replay)
        assert again.status_code == 200 and again.json()["created"] is False, again.text
    # Once the default is off, the same order still answers its task: a replay never moves.
    monkeypatch.delenv(service.DEFAULT_RAIL_ENV)
    assert on("POST", TRAIN, _order()).status_code == 200


def test_the_default_rail_waits_for_the_rl_acknowledgement(on, monkeypatch):  # noqa: F811
    monkeypatch.setenv(service.DEFAULT_RAIL_ENV, "collector")
    monkeypatch.setenv(service.ORDER_PRICING_ENV, "contract")
    monkeypatch.setenv(service.COLLECTOR_RAIL_ENV, "1")         # the corpus acknowledgement alone
    created = on("POST", TRAIN, _order())
    assert created.status_code == 201, created.text
    params = on.registry["entries"][TASK].params
    # On the weights, so by auction: a contract's debts are taken from J+2 pay only.
    assert payout_rail(params) == "native" and params["pricing"] == "auction"


def test_contract_pricing_alone_leaves_a_training_order_on_the_weights_by_auction(on, fleet, monkeypatch):  # noqa: F811
    monkeypatch.setenv(service.ORDER_PRICING_ENV, "contract")
    monkeypatch.delenv(service.DEFAULT_RAIL_ENV, raising=False)
    assert on("POST", TRAIN, _order()).status_code == 201
    params = on.registry["entries"][TASK].params
    assert payout_rail(params) == "native" and params["pricing"] == "auction"


def test_an_order_asking_the_collector_rail_is_priced_by_contract_where_the_deployment_says_so(  # noqa: F811
        on, fleet, monkeypatch):
    monkeypatch.setenv(service.ORDER_PRICING_ENV, "contract")
    assert on("POST", TRAIN, _order(**RAIL)).status_code == 201
    assert on.registry["entries"][TASK].params["pricing"] == "contract"


def test_a_misconfigured_pricing_declares_nothing(on, fleet, monkeypatch):  # noqa: F811
    monkeypatch.setenv(service.ORDER_PRICING_ENV, "contracts")
    refused = on("POST", TRAIN, _order(**RAIL))
    assert refused.status_code == 503 and "order_pricing_misconfigured" in refused.text
    assert TASK not in on.registry["entries"]


def test_a_contract_entry_off_the_collector_rail_is_refused_where_it_is_built():
    with pytest.raises(ValueError, match="collector rail"):
        training.training_entry(training.CreateTraining.model_validate(_order()), task_prefix="order-",
                                price_params={}, created_at=0.0, pricing="contract")


def test_an_order_on_the_weights_is_not_moved_to_the_collector_by_a_replay(on, fleet):  # noqa: F811
    assert on("POST", TRAIN, _order()).status_code == 201
    moved = on("POST", TRAIN, _order(**RAIL))
    assert moved.status_code == 409 and "task_exists_on_another_payout_rail" in moved.text
    assert payout_rail(on.registry["entries"][TASK].params) == "native"


@pytest.mark.parametrize("stored", [RAIL, {}])
def test_another_order_under_the_id_on_the_other_rail_reused_the_id(on, fleet, stored):  # noqa: F811
    assert on("POST", TRAIN, _order(**stored)).status_code == 201
    other = {} if stored else RAIL
    reused = on("POST", TRAIN, _order(batch_groups=64, **other))
    assert reused.status_code == 409 and "training_id_reused" in reused.text


def test_the_answer_names_the_first_period_the_registry_wrote(on, fleet, monkeypatch):  # noqa: F811
    from reliquary.infrastructure import task_registry_store as store

    prepared = cp.period_of(time.time())
    # The registry write happens in the next period: the request crossed a boundary since it was prepared.
    later = cp.period_end(prepared) + 1.0
    monkeypatch.setattr(store, "time", SimpleNamespace(time=lambda: later))
    created = on("POST", TRAIN, _order(**RAIL))
    assert created.status_code == 201, created.text
    written = payout_rail_from(on.registry["entries"][TASK].params)
    assert written == cp.period_of(later) > prepared
    assert created.json()["payout_rail_from"] == written
    assert on("GET", f"{TRAIN}/{TASK}").json()["payout_rail_from"] == written
