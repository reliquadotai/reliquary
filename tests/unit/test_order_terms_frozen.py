"""What an order on the collector rail pays under (its price ceiling as it was
converted, its input price, the USD prices kept beside them, how it is priced)
is named when the order is declared, and no write changes it after: the payer
values each archive at the rate of the ceiling in the registry, read days after
the work. Its cap can change. An order paid by the weights is not held to this."""

from __future__ import annotations

import asyncio
from dataclasses import replace

import pytest

from reliquary.validator import corpus_periods as cp
from tests.unit.test_jobs_cli import _create_args, _rl_entry, bucket, registry  # noqa: F401
from tests.unit.test_payout_rail import NATIVE, PAID, WORK, _entry

SET_AT = 1_796_400_000.0
EMISSION = 150.0
PRICED = dict(usd_per_mtoken_input=0.5, usd_per_mtoken_output=2.0, alpha_usd=4.0, tao_usd=400.0,
              miner_alpha_per_period=EMISSION, set_at=SET_AT)
CEILING = cp.usd_price_params(**PRICED)
MODE = {"pricing": "contract", "contract_window_seconds": 120}
EVERY_TERM = ("max_price_per_token", "max_price_alpha_per_mtoken", "max_price_miner_alpha_per_period",
              "max_price_set_at", "max_price_input_per_token", "max_price_input_alpha_per_mtoken",
              "max_price_usd_per_mtoken_input", "max_price_usd_per_mtoken_output", "max_price_alpha_usd",
              "max_price_tao_usd", "pricing", "auction_initial_leases", "auction_backlog_low",
              "auction_backlog_high", "contract_window_seconds", "audit_cost_alpha_per_mtoken")


def _order(task_id=PAID, *, collector=True, **params):
    rail = {"payout_rail": "collector", "payout_rail_from": WORK} if collector else {}
    return _entry(task_id, **{**CEILING, **MODE, **rail, **params})


def _again(**changed):
    """The same ceiling converted again, with ``changed`` of what it was converted from."""
    return cp.usd_price_params(**{**PRICED, **changed})


def test_the_terms_of_an_order_are_every_value_its_price_was_declared_with():
    from reliquary.corpus.token_auction import AUCTION_PARAMS, CONTRACT_PARAMS
    from reliquary.shared import task_registry as tr

    assert set(EVERY_TERM) == {*tr.MAX_PRICE_PARAMS, *tr.MAX_PRICE_INPUT_PARAMS, *tr.MAX_PRICE_USD_PARAMS,
                               *AUCTION_PARAMS, *CONTRACT_PARAMS}
    order = _order()
    tr.validate_entry(order)
    assert tr.order_terms(order.params) == {**CEILING, **MODE}
    # The cap, the rail and the rest of the incentive are not terms; an order with no price has none.
    assert not {"cap", "floor", "payout_rail", "payout_rail_from", "settlement"} & set(tr.order_terms(order.params))
    assert tr.order_terms(_entry().params) == {} and tr.order_terms(None) == {}


def test_a_cap_change_alone_keeps_every_term_as_the_registry_holds_it():
    from reliquary.shared.task_registry import order_terms, parse_registry, render_registry, set_cap

    order = _order()
    read = parse_registry(render_registry(set_cap({PAID: order}, PAID, 0.02)))[PAID]
    assert read.params["cap"] == 0.02
    # The input price, the output price, the mode, the rate and the day they were set.
    for name in ("max_price_input_per_token", "max_price_per_token", "pricing",
                 "max_price_miner_alpha_per_period", "max_price_set_at"):
        assert read.params[name] == order.params[name], name
    assert order_terms(read.params) == order_terms(order.params) == {**CEILING, **MODE}
    # Read again and lowered again: still the terms of the declaration.
    again = parse_registry(render_registry(set_cap({PAID: read}, PAID, 0.0)))[PAID]
    assert order_terms(again.params) == {**CEILING, **MODE} and again.params["cap"] == 0.0


CHANGES = {
    "another price": ({"token_price": _again(usd_per_mtoken_output=3.0)}, "max_price_per_token"),
    # The same alpha per million tokens, converted at another emission: another pool share per token.
    "another rate at the same price": ({"token_price": _again(miner_alpha_per_period=EMISSION * 2)},
                                       "max_price_miner_alpha_per_period"),
    # The same price at the same rate, converted again on another day.
    "the same price set again": ({"token_price": _again(set_at=SET_AT + 86_400)}, "max_price_set_at"),
    "another input price": ({"token_price": _again(usd_per_mtoken_input=0.25)}, "max_price_input_per_token"),
    "the same alpha from other USD rates": (
        {"token_price": _again(usd_per_mtoken_input=1.0, usd_per_mtoken_output=4.0, alpha_usd=8.0)},
        "max_price_alpha_usd"),
    "no input price": ({"token_price": cp.price_params(0.5, EMISSION, SET_AT)}, "max_price_input_per_token"),
    "another mode": ({"pricing": {"pricing": "auction"}}, "pricing"),
    "another contract window": ({"pricing": {"pricing": "contract", "contract_window_seconds": 300}},
                                "contract_window_seconds"),
    "an audit cost": ({"pricing": {**MODE, "audit_cost_alpha_per_mtoken": 0.01}}, "audit_cost_alpha_per_mtoken"),
}


@pytest.mark.parametrize("change", sorted(CHANGES))
def test_no_price_mode_or_rate_changes_on_an_order_the_collector_pays(change):
    from reliquary.shared.task_registry import RegistryError, order_terms, set_cap

    asked, named = CHANGES[change]
    paid, native = _order(), _order(NATIVE, collector=False)
    before = {PAID: paid, NATIVE: native}
    with pytest.raises(RegistryError, match="paid by the collector") as refused:
        set_cap(before, PAID, None, **asked)
    assert named in str(refused.value)
    # With a new cap beside it, the change is refused whole: the cap is not written either.
    with pytest.raises(RegistryError, match="paid by the collector"):
        set_cap(before, PAID, 0.01, **asked)
    # The same change on an order the weights pay is the operator's to make.
    moved = set_cap(before, NATIVE, None, **asked)
    assert order_terms(moved[NATIVE].params) != order_terms(native.params)
    assert moved[PAID] == paid


@pytest.mark.parametrize("asked", [{"token_price": None}, {"pricing": None}],
                         ids=["the ceiling removed", "the mode removed"])
def test_a_term_is_not_removed_from_an_order_the_collector_pays(asked):
    from reliquary.shared.task_registry import RegistryError, set_cap

    with pytest.raises(RegistryError, match="paid by the collector"):
        set_cap({PAID: _order()}, PAID, None, **asked)
    # An order with a ceiling and no mode: its ceiling is not removed, and no mode is added.
    plain = _entry(PAID, **CEILING, payout_rail="collector", payout_rail_from=WORK)
    for change in ({"token_price": None}, {"pricing": {"pricing": "auction"}}):
        with pytest.raises(RegistryError, match="paid by the collector"):
            set_cap({PAID: plain}, PAID, None, **change)


def test_the_same_terms_written_again_are_no_change():
    from reliquary.shared.task_registry import order_terms, set_cap

    order = _order()
    same = set_cap({PAID: order}, PAID, 0.03, token_price=dict(CEILING), pricing=dict(MODE))[PAID]
    assert same.params["cap"] == 0.03 and order_terms(same.params) == order_terms(order.params)
    # Nothing but the cap, and what follows it, moved.
    assert {k for k in same.params if same.params[k] != order.params.get(k)} == {"cap", "floor", "tail_cap"}


def test_no_write_changes_what_an_order_on_the_collector_rail_pays_under():
    from reliquary.shared.task_registry import RegistryError, require_order_terms_unchanged

    paid, native = _order(), _order(NATIVE, collector=False)
    before = {PAID: paid, NATIVE: native}

    def write(task_id, **params):
        entry = before[task_id]
        kept = {k: v for k, v in entry.params.items() if params.get(k, 0) is not None}
        return {**before, task_id: replace(entry, params={**kept, **{k: v for k, v in params.items()
                                                                    if v is not None}})}

    require_order_terms_unchanged(before, before)
    require_order_terms_unchanged(before, write(PAID, cap=0.01, floor=0.01, tail_cap=0.05))
    require_order_terms_unchanged({NATIVE: native}, before)                 # a new order names its terms
    require_order_terms_unchanged(before, {NATIVE: native})                 # a removal is the rail guard's
    held = [name for name in EVERY_TERM if name in paid.params]
    assert set(held) == {*CEILING, *MODE}
    for name in EVERY_TERM:
        value = paid.params.get(name)
        other = "auction" if name == "pricing" else (value or 1) * 2
        with pytest.raises(RegistryError, match=name):
            require_order_terms_unchanged(before, write(PAID, **{name: other}))
        if name in held:
            with pytest.raises(RegistryError, match=name):
                require_order_terms_unchanged(before, write(PAID, **{name: None}))
        # An order the weights pay may be given any of them.
        require_order_terms_unchanged(before, write(NATIVE, **{name: other}))
    # Every changed term is named, and the task.
    with pytest.raises(RegistryError) as refused:
        require_order_terms_unchanged(before, write(PAID, max_price_set_at=SET_AT + 1, pricing="auction"))
    assert all(part in str(refused.value) for part in (repr(PAID), "max_price_set_at, pricing"))
    # The order is held by the rail it was on before the write, whatever the write says of it.
    off_rail = write(PAID, payout_rail=None, payout_rail_from=None, max_price_set_at=SET_AT + 1)
    with pytest.raises(RegistryError, match="max_price_set_at"):
        require_order_terms_unchanged(before, off_rail)


def _store(monkeypatch, entries):
    from reliquary.infrastructure import task_registry_store as store

    held = {"entries": dict(entries), "written": []}

    async def read_registry(**_):
        return dict(held["entries"]), "etag"

    async def write_registry(updated, etag, **_):
        held["written"].append(updated)
        held["entries"] = dict(updated)

    monkeypatch.setattr(store, "read_registry", read_registry)
    monkeypatch.setattr(store, "write_registry", write_registry)
    return store, held


def test_the_registry_store_refuses_any_write_that_changes_a_collector_orders_terms(monkeypatch):
    from reliquary.shared.task_registry import RegistryError, order_terms

    paid = _order()
    store, held = _store(monkeypatch, {PAID: paid})
    # Whatever the change function is: one that does not go through ``set_cap`` is held to it too.
    converted = lambda entries: {PAID: replace(paid, params={**paid.params, **_again(set_at=SET_AT + 1)})}  # noqa: E731
    with pytest.raises(RegistryError, match="max_price_set_at"):
        asyncio.run(store._mutate(converted, attempts=1))
    with pytest.raises(RegistryError, match="paid by the collector"):
        asyncio.run(store.set_task_cap(PAID, None, token_price=_again(miner_alpha_per_period=EMISSION * 2)))
    with pytest.raises(RegistryError, match="paid by the collector"):
        asyncio.run(store.set_task_cap(PAID, 0.01, pricing=None))
    assert held["written"] == []
    asyncio.run(store.set_task_cap(PAID, 0.01))
    (written,) = held["written"]
    assert written[PAID].params["cap"] == 0.01 and order_terms(written[PAID].params) == {**CEILING, **MODE}


def test_an_order_on_the_collector_rail_is_declared_with_its_price_ceiling(monkeypatch):
    from reliquary.infrastructure import task_registry_store as store
    from reliquary.shared.task_registry import (
        RegistryError, parse_registry, render_registry, require_collector_order_names_its_price,
    )

    monkeypatch.setattr(store.time, "time", lambda: cp.period_end(WORK) - 1)
    before = {"default": _rl_entry("default", 0.5)}
    unpriced = _entry(PAID, payout_rail="collector", payout_rail_from=WORK)
    with pytest.raises(RegistryError, match="no price ceiling"):
        require_collector_order_names_its_price(unpriced)
    with pytest.raises(RegistryError, match="no price ceiling"):
        store._create(before, unpriced)
    # A ceiling is every one of its values.
    with pytest.raises(RegistryError, match="no price ceiling"):
        require_collector_order_names_its_price(replace(unpriced, params={
            **unpriced.params, "max_price_per_token": CEILING["max_price_per_token"]}))
    require_collector_order_names_its_price(_order())
    require_collector_order_names_its_price(_entry(NATIVE))              # the weights pay it its cap
    assert store._create(before, _order())[PAID].params["max_price_per_token"] == CEILING["max_price_per_token"]
    assert NATIVE in store._create(before, _entry(NATIVE))
    # Not an invariant of the object: a registry that already holds such an order still reads.
    assert PAID in parse_registry(render_registry({**before, PAID: unpriced}))


def _collector_args(*extra, **overrides):
    return [*_create_args(**{"--payout-rail": "collector", **overrides}), "--fleet-skips-collector-rail", *extra]


def test_jobs_create_declares_a_collector_order_only_with_its_price(bucket, registry):  # noqa: F811
    from typer.testing import CliRunner

    from reliquary.cli.main import app

    registry["entries"] = {"default": _rl_entry("default", 0.5)}
    refused = CliRunner().invoke(app, _collector_args())
    assert refused.exit_code == 1 and "no price ceiling" in refused.output
    assert "--max-price-alpha-per-mtoken" in refused.output
    # Refused before either write: no manifest, no task.
    assert "corpus-run" not in registry["entries"] and not bucket.objects
    done = CliRunner().invoke(app, _collector_args(
        "--max-price-alpha-per-mtoken", "0.9", "--max-price-input-alpha-per-mtoken", "0.3",
        "--miner-emission-alpha-per-day", "2952"))
    assert done.exit_code == 0, done.output
    params = registry["entries"]["corpus-run"].params
    per_period = 2952 * cp.PERIOD_SECONDS / 86400
    assert params["payout_rail"] == "collector"
    assert params["max_price_miner_alpha_per_period"] == pytest.approx(per_period)
    assert params["max_price_per_token"] == pytest.approx(0.9e-6 / per_period)
    assert params["max_price_input_per_token"] == pytest.approx(0.3e-6 / per_period)


def test_jobs_create_takes_the_price_options_together_and_on_either_rail(bucket, registry):  # noqa: F811
    from typer.testing import CliRunner

    from reliquary.cli.main import app

    registry["entries"] = {"default": _rl_entry("default", 0.5)}
    for alone in (["--max-price-input-alpha-per-mtoken", "0.3"], ["--miner-emission-alpha-per-day", "2952"]):
        refused = CliRunner().invoke(app, _create_args() + alone)
        assert refused.exit_code == 1 and "go with --max-price-alpha-per-mtoken" in refused.output
    bad = CliRunner().invoke(app, _create_args() + ["--max-price-alpha-per-mtoken", "-1",
                                                    "--miner-emission-alpha-per-day", "2952"])
    assert bad.exit_code == 1 and "corpus-run" not in registry["entries"] and not bucket.objects
    native = CliRunner().invoke(app, _create_args() + ["--max-price-alpha-per-mtoken", "0.9",
                                                       "--miner-emission-alpha-per-day", "2952"])
    assert native.exit_code == 0, native.output
    params = registry["entries"]["corpus-run"].params
    assert "payout_rail" not in params and params["max_price_alpha_per_mtoken"] == 0.9


def test_tasks_set_cap_changes_the_cap_of_a_collector_order_and_nothing_it_pays_under(registry):  # noqa: F811
    from typer.testing import CliRunner

    from reliquary.cli.main import app
    from reliquary.shared.task_registry import order_terms

    registry["entries"] = {"default": _rl_entry("default", 0.5), PAID: _order()}

    def run(*args):
        return CliRunner().invoke(app, ["tasks", "set-cap", "--task-id", PAID, *args])

    for refused in (run("--max-price-alpha-per-mtoken", "0.9", "--miner-emission-alpha-per-day", "2952"),
                    run("--clear-max-price"), run("--pricing", "auction"), run("--pricing", "none"),
                    run("--cap", "0.01", "--pricing", "contract", "--contract-window-seconds", "300")):
        assert refused.exit_code == 1 and "paid by the collector" in refused.output, refused.output
    assert registry["entries"][PAID] == _order()
    lowered = run("--cap", "0.01")
    assert lowered.exit_code == 0, lowered.output
    after = registry["entries"][PAID].params
    assert after["cap"] == 0.01 and order_terms(after) == {**CEILING, **MODE}


def test_contract_pricing_is_refused_on_an_order_the_weights_pay():
    from reliquary.shared.task_registry import RegistryError, require_contract_order_on_collector_rail

    with pytest.raises(RegistryError, match="contract pricing needs the collector rail"):
        require_contract_order_on_collector_rail(_entry(NATIVE, **CEILING))
    require_contract_order_on_collector_rail(_order())
    require_contract_order_on_collector_rail(_entry(NATIVE, mechanism="rl", **CEILING))   # not an order


def test_the_cli_refuses_contract_pricing_on_a_task_the_weights_pay(monkeypatch):
    from typer.testing import CliRunner

    from reliquary.cli.main import app

    store, held = _store(monkeypatch, {NATIVE: _entry(NATIVE, **CEILING), PAID: _order()})
    refused = CliRunner().invoke(app, ["tasks", "set-cap", "--task-id", NATIVE, "--pricing", "contract"])
    assert refused.exit_code == 1
    assert "contract pricing needs the collector rail" in refused.output
    assert held["written"] == []
    # An order on the collector rail already priced by contract keeps it.
    ok = CliRunner().invoke(app, ["tasks", "set-cap", "--task-id", PAID, "--pricing", "contract",
                                  "--contract-window-seconds", "120"])
    assert ok.exit_code == 0, ok.output
