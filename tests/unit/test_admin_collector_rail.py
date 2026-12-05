"""An order declared on the collector rail: the weights give it none, and the payer pays it at J+2."""

from __future__ import annotations

import time
from dataclasses import replace

import pytest

from reliquary.admin import service
from reliquary.shared.task_registry import payout_rail, payout_rail_from
from reliquary.validator import corpus_periods as cp
from tests.unit.test_admin_base_order import _base_order
from tests.unit.test_admin_eval_jobs import admin  # noqa: F401
from tests.unit.test_admin_token_ceilings import CEILING, rates  # noqa: F401
from tests.unit.test_jobs_cli import registry  # noqa: F401
from tests.unit.test_order_pinned import _on_upload, _order, pins  # noqa: F401

RAIL = {"max_price_usd_per_mtoken": CEILING, "payout_rail": "collector"}
JOBS = "/admin/v1/jobs"


@pytest.fixture
def fleet(monkeypatch):
    """The deployment's word that every validator with a permit skips the collector rail."""
    monkeypatch.setenv(service.COLLECTOR_RAIL_ENV, "1")


def test_an_order_is_declared_on_the_collector_rail_from_the_current_period(admin, pins, rates, fleet):  # noqa: F811
    before = cp.period_of(time.time())
    created = admin("POST", JOBS, _order(**RAIL))
    assert created.status_code == 201, created.text
    params = admin.registry["entries"]["order-eval-p1"].params
    assert payout_rail(params) == "collector"
    # Every period it will ever work in is the collector's to pay.
    assert before <= payout_rail_from(params) <= cp.period_of(time.time())
    # The rate the payer pays at is frozen with the ceiling, in the same write.
    assert cp.max_price(params) is not None and cp.price_view(params)["miner_alpha_per_period"] is not None
    answer = created.json()
    assert (answer["payout_rail"], answer["payout_rail_from"]) == ("collector", payout_rail_from(params))
    task = admin("GET", f"{JOBS}/order-eval-p1/status").json()["tasks"][0]
    assert (task["payout_rail"], task["payout_rail_from"]) == ("collector", payout_rail_from(params))


def test_a_generation_order_goes_on_the_collector_rail_the_same_way(admin, pins, rates, fleet):  # noqa: F811
    created = admin("POST", JOBS, {**_on_upload(admin, seed=11), **RAIL})
    assert created.status_code == 201, created.text
    params = admin.registry["entries"]["order-gen-p1"].params
    assert payout_rail(params) == "collector" and cp.max_price(params) is not None
    assert created.json()["payout_rail_from"] == payout_rail_from(params)


def test_an_order_is_paid_by_the_weights_unless_it_names_the_collector(admin, pins, rates, fleet):  # noqa: F811
    created = admin("POST", JOBS, _order(max_price_usd_per_mtoken=CEILING))
    assert created.status_code == 201, created.text
    params = admin.registry["entries"]["order-eval-p1"].params
    assert payout_rail(params) == "native" and payout_rail_from(params) is None
    assert "payout_rail" not in params and "payout_rail" not in created.json()


@pytest.mark.parametrize("word", [None, "0", "true", "yes"])
def test_nothing_goes_on_the_collector_rail_until_the_deployment_says_the_fleet_skips_it(
        admin, pins, rates, monkeypatch, word):  # noqa: F811
    if word is None:
        monkeypatch.delenv(service.COLLECTOR_RAIL_ENV, raising=False)
    else:
        monkeypatch.setenv(service.COLLECTOR_RAIL_ENV, word)
    stored, declared = dict(admin.bucket.objects), dict(admin.registry["entries"])
    for path in (JOBS, f"{JOBS}/validate"):
        refused = admin("POST", path, _order(**RAIL))
        assert refused.status_code == 409, refused.text
        assert service.COLLECTOR_RAIL_ENV in refused.text
    assert "order-eval-p1" not in admin.registry["entries"]
    assert rates["reads"] == 0
    # The refusal comes before the first durable write: no manifest, no order record, no task.
    assert admin.bucket.objects == stored and admin.registry["entries"] == declared
    for document in ("/admin/v1/architectures", "/admin/v1/task-catalog"):
        assert admin("GET", document).json()["orders"]["collector_rail"] is False


def test_a_refused_order_leaves_nothing_a_native_one_would_have_written(admin, pins, rates, monkeypatch):  # noqa: F811
    monkeypatch.delenv(service.COLLECTOR_RAIL_ENV, raising=False)
    stored = set(admin.bucket.objects)
    assert admin("POST", JOBS, _order(**RAIL)).status_code == 409
    assert set(admin.bucket.objects) == stored
    # The same order on the weights writes its order record and its manifest: what the refusal must not leave.
    assert admin("POST", JOBS, _order(max_price_usd_per_mtoken=CEILING)).status_code == 201
    written = set(admin.bucket.objects) - stored
    assert any(key.endswith("jobs/order-eval-p1.json") for key in written) and len(written) >= 2


def test_the_answer_names_the_first_period_the_registry_wrote(admin, pins, rates, fleet, monkeypatch):  # noqa: F811
    from types import SimpleNamespace

    from reliquary.infrastructure import task_registry_store as store

    prepared = cp.period_of(time.time())
    # The registry write happens in the next period: the request crossed a boundary since it was prepared.
    later = cp.period_end(prepared) + 1.0
    monkeypatch.setattr(store, "time", SimpleNamespace(time=lambda: later))
    created = admin("POST", JOBS, _order(**RAIL))
    assert created.status_code == 201, created.text
    written = payout_rail_from(admin.registry["entries"]["order-eval-p1"].params)
    assert written == cp.period_of(later) > prepared
    # The answer is the entry as written, not as prepared: no period before the declaration is the collector's.
    assert created.json()["payout_rail_from"] == written
    task = admin("GET", f"{JOBS}/order-eval-p1/status").json()["tasks"][0]
    assert task["payout_rail_from"] == written
    # A replay answers the same stored period.
    replay = admin("POST", JOBS, _order(**RAIL))
    assert (replay.status_code, replay.json()["payout_rail_from"]) == (200, written)


def test_a_collector_rail_order_names_its_price_ceiling(admin, pins, rates, fleet):  # noqa: F811
    # With no ceiling there is no frozen rate: the payer would hold every period of it for a person.
    refused = admin("POST", JOBS, _order(payout_rail="collector"))
    assert refused.status_code == 422 and "price ceiling" in refused.text
    assert "order-eval-p1" not in admin.registry["entries"]


def test_the_base_order_is_never_on_the_collector_rail(admin, pins, fleet):  # noqa: F811
    refused = admin("POST", JOBS, _base_order(payout_rail="collector"))
    assert refused.status_code == 422 and "base order" in refused.text
    assert "order-gen-base-1" not in admin.registry["entries"]


@pytest.mark.parametrize("rail", ["native", "Collector", "", 1])
def test_only_the_collector_is_named(admin, pins, rates, fleet, rail):  # noqa: F811
    assert admin("POST", JOBS, _order(**{**RAIL, "payout_rail": rail})).status_code == 422
    assert "order-eval-p1" not in admin.registry["entries"]


def test_a_replay_answers_the_stored_task_with_its_first_period(admin, pins, rates, fleet, monkeypatch):  # noqa: F811
    assert admin("POST", JOBS, _order(**RAIL)).status_code == 201
    entries = admin.registry["entries"]
    first = payout_rail_from(entries["order-eval-p1"].params) - 5
    # As if it had been declared five periods ago.
    entries["order-eval-p1"] = replace(entries["order-eval-p1"],
                                      params={**entries["order-eval-p1"].params, "payout_rail_from": first})
    stored = dict(entries["order-eval-p1"].params)
    # A replay declares nothing: it needs neither the rate nor the deployment's word again.
    rates["down"] = True
    monkeypatch.delenv(service.COLLECTOR_RAIL_ENV)
    replay = admin("POST", JOBS, _order(**RAIL))
    assert replay.status_code == 200, replay.text
    assert (replay.json()["created"], replay.json()["payout_rail_from"]) == (False, first)
    assert entries["order-eval-p1"].params == stored


def test_an_order_asked_with_no_rail_replays_its_stored_collector_task(admin, pins, rates, fleet):  # noqa: F811
    assert admin("POST", JOBS, _order(**RAIL)).status_code == 201
    replay = admin("POST", JOBS, _order(max_price_usd_per_mtoken=CEILING))
    assert replay.status_code == 200, replay.text
    assert (replay.json()["created"], replay.json()["payout_rail"]) == (False, "collector")
    assert admin("POST", f"{JOBS}/validate", _order(max_price_usd_per_mtoken=CEILING)).status_code == 200
    assert payout_rail(admin.registry["entries"]["order-eval-p1"].params) == "collector"


def test_a_default_collector_order_is_replayed_after_the_default_goes_off(admin, pins, rates, fleet, monkeypatch):  # noqa: F811
    monkeypatch.setenv(service.DEFAULT_RAIL_ENV, "collector")
    assert admin("POST", JOBS, _order(max_price_usd_per_mtoken=CEILING)).status_code == 201
    monkeypatch.delenv(service.DEFAULT_RAIL_ENV)
    replay = admin("POST", JOBS, _order(max_price_usd_per_mtoken=CEILING))
    assert replay.status_code == 200, replay.text
    assert (replay.json()["created"], replay.json()["payout_rail"]) == (False, "collector")


def test_an_order_on_the_weights_is_not_moved_to_the_collector_by_a_replay(admin, pins, rates, fleet):  # noqa: F811
    assert admin("POST", JOBS, _order(max_price_usd_per_mtoken=CEILING)).status_code == 201
    moved = admin("POST", JOBS, _order(**RAIL))
    assert moved.status_code == 409 and "task_exists_on_another_payout_rail" in moved.text
    assert payout_rail(admin.registry["entries"]["order-eval-p1"].params) == "native"


def test_a_validation_shows_the_rail_and_writes_nothing(admin, pins, rates, fleet):  # noqa: F811
    checked = admin("POST", f"{JOBS}/validate", _order(**RAIL))
    assert checked.status_code == 200, checked.text
    assert checked.json()["task"]["incentive"]["params"]["payout_rail"] == "collector"
    assert "order-eval-p1" not in admin.registry["entries"]
    for document in ("/admin/v1/architectures", "/admin/v1/task-catalog"):
        assert admin("GET", document).json()["orders"]["collector_rail"] is True


@pytest.fixture
def default_rail(monkeypatch):
    monkeypatch.setenv(service.DEFAULT_RAIL_ENV, "collector")


def test_new_priced_order_goes_on_the_collector_rail_by_default(admin, pins, rates, fleet, default_rail):  # noqa: F811
    created = admin("POST", JOBS, _order(max_price_usd_per_mtoken=CEILING))
    assert created.status_code == 201, created.text
    assert payout_rail(admin.registry["entries"]["order-eval-p1"].params) == "collector"
    assert created.json()["payout_rail"] == "collector"
    checked = admin("POST", f"{JOBS}/validate", _order(max_price_usd_per_mtoken=CEILING, job_id="order-eval-p2"))
    assert checked.json()["task"]["incentive"]["params"]["payout_rail"] == "collector"


def test_default_rail_needs_the_fleet_variable(admin, pins, rates, monkeypatch, default_rail):  # noqa: F811
    monkeypatch.delenv(service.COLLECTOR_RAIL_ENV, raising=False)
    created = admin("POST", JOBS, _order(max_price_usd_per_mtoken=CEILING))
    assert created.status_code == 201, created.text
    assert payout_rail(admin.registry["entries"]["order-eval-p1"].params) == "native"


def test_default_rail_leaves_an_unpriced_order_native(admin, pins, rates, fleet, default_rail):  # noqa: F811
    assert admin("POST", JOBS, _order()).status_code == 201
    assert payout_rail(admin.registry["entries"]["order-eval-p1"].params) == "native"


def test_base_order_stays_native_with_the_default(admin, pins, fleet, default_rail):  # noqa: F811
    created = admin("POST", JOBS, _base_order())
    assert created.status_code == 201, created.text
    assert "payout_rail" not in created.json()
    assert payout_rail(admin.registry["entries"]["order-gen-base-1"].params) == "native"


def test_explicit_rail_is_kept(admin, pins, rates, fleet, default_rail):  # noqa: F811
    assert admin("POST", JOBS, _order(**RAIL)).status_code == 201
    assert payout_rail(admin.registry["entries"]["order-eval-p1"].params) == "collector"
    refused = admin("POST", JOBS, _order(payout_rail="collector", job_id="order-eval-p2"))
    assert refused.status_code == 422 and "price ceiling" in refused.text


def test_contract_pricing_only_on_the_collector_rail(admin, pins, rates, fleet, monkeypatch):  # noqa: F811
    from reliquary.corpus.token_auction import PRICING_PARAM

    monkeypatch.setenv(service.ORDER_PRICING_ENV, "contract")
    assert admin("POST", JOBS, _order(max_price_usd_per_mtoken=CEILING)).status_code == 201
    assert admin.registry["entries"]["order-eval-p1"].params[PRICING_PARAM] == "auction"
    assert admin("POST", JOBS, _order(job_id="order-eval-p2", **RAIL)).status_code == 201
    assert admin.registry["entries"]["order-eval-p2"].params[PRICING_PARAM] == "contract"


def test_replay_answers_the_stored_rail(admin, pins, rates, fleet, monkeypatch):  # noqa: F811
    assert admin("POST", JOBS, _order(max_price_usd_per_mtoken=CEILING)).status_code == 201
    monkeypatch.setenv(service.DEFAULT_RAIL_ENV, "collector")
    replay = admin("POST", JOBS, _order(max_price_usd_per_mtoken=CEILING))
    assert replay.status_code == 200, replay.text
    assert replay.json()["created"] is False
    assert payout_rail(admin.registry["entries"]["order-eval-p1"].params) == "native"
    assert "payout_rail" not in replay.json()


def test_without_the_fleet_variable_a_no_rail_order_never_reads_the_registry_for_its_rail(
        admin, pins, rates, monkeypatch):  # noqa: F811
    from reliquary.infrastructure import task_registry_store as store

    monkeypatch.delenv(service.COLLECTOR_RAIL_ENV, raising=False)

    async def unreadable(**_):
        raise AssertionError("the registry was read")

    monkeypatch.setattr(store, "read_registry", unreadable)
    # Refused for its body before anything reads the bucket.
    refused = admin("POST", JOBS, _order(job_id="order-7", max_price_usd_per_mtoken=CEILING))
    assert refused.status_code == 422, refused.text
