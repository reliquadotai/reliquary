"""A training order on the collector rail, end to end: the admin's training entry, the registry write and read,
the RL controller's settings and auction, the RL ledger's period archive, and the payer's valuation of it at the
rate frozen in the registry. Pins the ceiling's float from the registry to the payer."""
from __future__ import annotations

import asyncio
import json
import math
from fractions import Fraction

import pytest

from reliquary.admin import service, training
from reliquary.infrastructure import task_registry_store as store
from reliquary.ledger import obligations as ob
from reliquary.ledger import sources
from reliquary.validator import corpus_periods as cp
from reliquary.validator.rl_auction import RlAuctions
from reliquary.validator.rl_async_service import rl_async_settings
from reliquary.validator.rl_ledger import LedgerConfig, RlPayLedger
from tests.unit.test_admin_eval_jobs import admin  # noqa: F401
from tests.unit.test_admin_token_ceilings import rates  # noqa: F401
from tests.unit.test_admin_training import _order, on  # noqa: F401
from tests.unit.test_jobs_cli import registry  # noqa: F401
from tests.unit.test_rl_ledger import priced, trained
from tests.unit.test_rl_submit import NOW, book, service as submissions, small_cap  # noqa: F401

TASK = "order-train-t1"


def test_a_collector_rail_order_is_paid_at_the_rate_frozen_in_the_registry(on, book, tmp_path,  # noqa: F811
                                                                           monkeypatch):
    monkeypatch.setenv(service.COLLECTOR_RAIL_ENV, "1")
    monkeypatch.setenv(training.RL_COLLECTOR_RAIL_ENV, "1")
    # The admin: a real training entry on the collector rail, written to the registry.
    created = on("POST", "/admin/v1/training", _order(payout_rail="collector"))
    assert created.status_code == 201, created.text
    declared, _ = asyncio.run(store.read_registry(strict=False))
    entry = declared[TASK]

    # The RL controller: its settings and auction from the registry entry, as build_rl_async makes them.
    settings = rl_async_settings(entry, float(entry.params["cap"]), max_tokens=lambda env: 4000, environ={})
    assert settings.payout_rail_from == entry.params["payout_rail_from"] and not settings.pay_outage_fill
    auctions = RlAuctions.from_params(settings.auction, settings.targets, batch_groups=settings.batch_groups,
                                      task_id=settings.task_id)
    subs = submissions(book, probation_groups=0)
    ledger = RlPayLedger(book, subs, priced(book),
                         LedgerConfig(task_id=settings.task_id, cap=settings.cap,
                                      outage_fill=settings.pay_outage_fill, collector_from=settings.payout_rail_from),
                         clock=lambda: NOW)
    ledger.auctions = auctions
    period = cp.period_of(NOW)
    assert period >= settings.payout_rail_from
    trained(book, subs, 1, hotkey="A")
    trained(book, subs, 2, hotkey="B")
    trained(book, subs, 3, hotkey="B")
    # Each lease at its own price under the ceiling, as the auction clears it.
    book.db.execute("UPDATE rl_leases SET price=?", (auctions.params.ceiling / 3,))
    book.db.commit()
    ledger.ingest()
    (doc,) = ledger.settle(cp.period_end(period) + 200)
    assert (doc["payout_rail"], doc["pricing"], doc["job_id"]) == ("collector", "auction", TASK)
    assert doc["rewards_by_hotkey"]["B"] == pytest.approx(2 * doc["rewards_by_hotkey"]["A"])

    # The archive as the payer reads it back from storage, and the registry as it reads it.
    path = tmp_path / "archives" / TASK / f"{doc['work_period']:010d}-{doc['entry_period']:010d}.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({**doc, "settled_at": cp.period_end(period) + 200}))
    refs = asyncio.run(sources.DirectoryArchives(tmp_path / "archives").refs(work_from=0))
    view = asyncio.run(sources.read_registry_ceilings())
    assert TASK in view.collector_tasks and view.collector_from[TASK] == entry.params["payout_rail_from"]
    (ceiling,) = view.ceilings[TASK]
    # The same float from the registry's params to the archive, through JSON.
    assert refs[0].document["max_price_per_token"] == ceiling.max_price_pool_share_per_token == cp.max_price(
        entry.params)
    rate = cp.price_view(entry.params)["miner_alpha_per_period"]
    assert ceiling.miner_alpha_per_period == rate and ceiling.pricing == ob.PRICING_AUCTION

    assert ob.valued_under(refs[0].document, view.ceilings[TASK], ob.RatePolicy()) == (rate, ob.RATE_FROZEN,
                                                                                         ceiling)
    ledger_view = ob.build_ledger(refs, ceilings=view.ceilings, pay_ceilings=view.pay_ceilings)
    assert ledger_view.anomalies == ()
    owed = {o.hotkey: o for o in ledger_view.obligations}
    assert set(owed) == {"A", "B"}
    for hotkey, share in doc["rewards_by_hotkey"].items():
        o = owed[hotkey]
        assert (o.rate_source, o.unit_type, o.archived_rail) == (ob.RATE_FROZEN, ob.UNIT_RL_ROLLOUTS, "collector")
        assert o.pool_share == share and o.alpha_per_share == rate
        assert o.amount_rao == math.floor(Fraction(share) * Fraction(rate) * ob.RAO_PER_ALPHA) > 0
