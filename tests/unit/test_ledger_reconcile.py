"""Settled shares against what the chain paid: the schedule is the weight
setter's own replay, valued at each epoch's own miner emission, so a chain
that paid the weights exactly reconciles whatever the orders' rates, and a
hotkey paid 2 % off fails the 1 % criterion."""

from __future__ import annotations

import asyncio
import math
from types import SimpleNamespace

import pytest

from reliquary.ledger import obligations as ob
from reliquary.ledger import reconcile as rc
from reliquary.validator import corpus_periods as cp
from reliquary.validator.weight_only import WeightOnlyValidator

GENESIS = cp.PERIOD_EPOCH
E = 147.60082398718242
TASK = "order-gen-recon"
CEILINGS = {TASK: [ob.Ceiling(miner_alpha_per_period=E, max_price_pool_share_per_token=1e-8,
                              pricing=ob.PRICING_FIXED)]}
FIRST = 23_700
CHECKPOINT = ("Org/Model-9B", "e" * 40)


class _Archives:
    def __init__(self, refs):
        self.refs = refs

    async def list(self, task_id):
        return sorted((r.work_period, r.entry_period) for r in self.refs if r.task_id == task_id)

    async def read(self, task_id, work, entry):
        for ref in self.refs:
            if (ref.task_id, ref.work_period, ref.entry_period) == (task_id, work, entry):
                return dict(ref.document)
        return None


def _refs():
    """Thirty periods of work by three hotkeys whose shares change over time."""
    refs = []
    for i in range(30):
        work = FIRST + i
        rewards = {"5A": 0.002 + 0.0001 * i, "5B": 0.004 if i < 15 else 0.0005}
        if i % 3 == 0:
            rewards["5C"] = 0.001
        tokens = {hk: int(v * 10**8) for hk, v in rewards.items()}
        tokens["5D"] = 50_000 if i % 4 else 0          # base-like work: tokens, no reward
        doc = {"task_id": TASK, "work_period": work, "rewards_by_hotkey": rewards, "cap": 0.02,
               "budget": 0.02, "max_price_per_token": 1e-8, "tokens": 10**6, "tokens_by_hotkey": tokens}
        # Frozen at settlement (R24); every fifth one predates the key, one had no table entry then (R22/R23).
        if i % 5 != 4:
            weight = None if i == 7 else 0.35
            doc["token_weight"] = {"checkpoint": f"{CHECKPOINT[0]}@{CHECKPOINT[1]}", "weight": weight,
                                   "table_version": 2}
            if weight is not None:
                doc["weighted_tokens_by_hotkey"] = {hk: v * weight for hk, v in tokens.items()}
        refs.append(ob.ArchiveRef(task_id=TASK, work_period=work, entry_period=work + 1 + (i % 2),
                                  document=doc, settled_at=cp.period_end(work) + 500))
    return refs


def _entry(cap=0.02):
    return SimpleNamespace(job_id="job-recon", params={"cap": cap, "settlement": cp.SETTLEMENT_PERIOD_EMA,
                                   "min_incentive_share": 0.0, "min_incentive_ramp_start": 0.0})


def _fixed_split(refs, period, share, entry=None):
    from reliquary.shared.token_weights import TokenWeights, with_weight

    table = with_weight(TokenWeights(), "Qwen/Qwen3.8-27B-FP8@" + "a" * 40, 1.0, reference=True)
    table = with_weight(table, f"{CHECKPOINT[0]}@{CHECKPOINT[1]}", 0.35)

    async def jobs(job_id):
        return SimpleNamespace(checkpoint_repo=CHECKPOINT[0], checkpoint_revision=CHECKPOINT[1])

    now = cp.period_end(period - 1, GENESIS) + 60
    return asyncio.run(WeightOnlyValidator._fixed_share_split({TASK: entry or _entry()}, share=share, table=table,
                                                              archives=_Archives(refs), jobs=jobs, now=now,
                                                              genesis=GENESIS))


MINERS = ("5A", "5B", "5C", "5D")


def _set_vector(ema, fixed, fixed_share):
    """The vector ``_submit_weights`` sets (the fixed share added at submit, the rest burnt to the owner), by
    hotkey: the production path, not ``_replay_ema(fixed=...)``."""
    from unittest.mock import AsyncMock, patch

    import reliquary.constants as C

    meta = SimpleNamespace(hotkeys=[*MINERS, "owner"], uids=[1, 2, 3, 4, 99],
                           coldkeys=[f"{hk}-cold" for hk in (*MINERS, "owner")], owner_hotkey="owner",
                           owner_coldkey="owner-cold")
    captured = {}

    async def capture(_subtensor, _wallet, _netuid, uids, weights):
        captured.update(zip(uids, weights))
        return True

    wallet = SimpleNamespace(hotkey=SimpleNamespace(ss58_address="5Validator"))
    with patch.object(C, "UID_BURN", None), patch.object(C, "PAYOUT_HOTKEY", None), \
            patch("reliquary.validator.weight_only.chain.get_metagraph", new=AsyncMock(return_value=meta)), \
            patch("reliquary.validator.weight_only.chain.set_weights", new=capture):
        validator = WeightOnlyValidator(wallet=wallet, netuid=81)
        validator._active_submit_epoch = 1
        assert asyncio.run(validator._submit_weights(object(), dict(ema), fixed_weights=fixed,
                                                     fixed_share=fixed_share))
    hotkey_of = dict(zip(meta.uids, meta.hotkeys))
    assert math.isclose(sum(captured.values()), 1.0, abs_tol=1e-12)
    return {hotkey_of[uid]: w for uid, w in captured.items() if hotkey_of[uid] != "owner" and w > 0}


def _native_weights(refs, period, *, fixed_share=0.0, entry=None, cuts=None):
    """What a weight-set at ``period`` pays, the way ``submit_once`` combines it: the tasks replayed and clamped
    to 1 - fixed_share (its cut into ``cuts[period]``), then the fixed share added at submit."""
    declared = {TASK: entry or _entry()}
    now = cp.period_end(period - 1, GENESIS) + 60
    periods = asyncio.run(WeightOnlyValidator._period_weights(declared, archives=_Archives(refs), now=now,
                                                              genesis=GENESIS))
    overflow = {}
    extra = {"fixed_share": fixed_share, "overflow": overflow} if fixed_share else {}
    ema = WeightOnlyValidator._replay_ema([], caps=WeightOnlyValidator._caps_by_task(declared),
                                          floors={TASK: (0.0, 0.0)}, periods=periods,
                                          period_caps=WeightOnlyValidator._period_caps_by_task(declared), **extra)
    if not fixed_share:
        return ema
    if cuts is not None:
        cuts[period] = overflow
    return _set_vector(ema, cp.replay(_fixed_split(refs, period, fixed_share, entry), period), fixed_share)


def _epochs(refs, *, lag, first_period, count, offset=700.0, skew=None, pot=E, fixed_share=0.0, entry=None,
            cuts=None, fixed_from_k=None):
    """Epochs whose pay is exactly the weights replayed ``lag`` epochs earlier, times the epoch's pot. The weights
    epoch ``k - lag`` set carry the fixed share from ``fixed_from_k`` on."""
    out = []
    for k in range(count):
        at = cp.period_end(first_period + k - 1, GENESIS) + offset
        period = rc.weight_period(at, lag_epochs=lag)
        share = fixed_share if fixed_from_k is None or k - lag >= fixed_from_k else 0.0
        pay = {hk: w * pot for hk, w in _native_weights(refs, period, fixed_share=share, entry=entry,
                                                        cuts=cuts).items()}
        if skew:
            pay = {hk: v * skew.get(hk, 1.0) for hk, v in pay.items()}
        out.append(rc.EpochPay(block=1000 + 360 * k, at=at, pay=pay, pot=pot))
    return out


def test_the_ema_factor_is_the_weight_setters_replay():
    for age in range(-1, cp.REPLAY_DEPTH + 3):
        replayed = cp.replay([{"entry_period": 10, "rewards_by_hotkey": {"h": 1.0}}], 10 + age)
        assert rc.ema_factor(age) == pytest.approx(replayed.get("h", 0.0), abs=1e-9)


def test_the_schedule_is_the_weight_setters_replay():
    refs = _refs()
    ledger = ob.build_ledger(refs, ceilings=CEILINGS)
    epoch = rc.EpochPay(block=1, at=0.0, pay={}, pot=1.0)
    for period in (FIRST + 2, FIRST + 10, FIRST + 29, FIRST + 40):
        native = _native_weights(refs, period)
        expected = rc.expected_alpha(ledger.shares, [epoch], [period])
        assert set(expected) == set(native)
        for hotkey, weight in native.items():
            assert expected[hotkey] == pytest.approx(weight, abs=1e-12)


def test_a_chain_paying_the_weights_exactly_reconciles_and_passes():
    refs = _refs()
    ledger = ob.build_ledger(refs, ceilings=CEILINGS)
    epochs = _epochs(refs, lag=1, first_period=FIRST + 26, count=30)
    start, end = epochs[0].at, epochs[-1].at + 1
    result = rc.reconcile(ledger.shares, epochs, start=start, end=end, lag_epochs=1,
                          earliest_entry=FIRST + 1)
    assert result["criterion"]["pass"] is True
    assert result["criterion"]["hotkeys_checked"] == 3
    for row in result["hotkeys"]:
        assert abs(row["gap"]) < 1e-6
    assert result["window"]["epochs"] == 30 and result["window"]["history_too_short"] is False
    fit = result["lag_fit"]
    assert min(fit, key=lambda lag: fit[lag]) == "1"


def _fixed_shares(refs, share, entry=None):
    """Every entry period's fixed share, as shares: a period's split is the same from any weight-set that reads it."""
    split = {}
    for period in range(FIRST, FIRST + 80):
        for doc in _fixed_split(refs, period, share, entry):
            split.setdefault(doc["entry_period"], doc)
    return rc.fixed_share_shares(split.values())


def test_the_schedule_with_the_fixed_share_is_the_weight_setters_replay():
    refs = _refs()
    shares = [*ob.build_ledger(refs, ceilings=CEILINGS).shares, *_fixed_shares(refs, 0.10)]
    epoch = rc.EpochPay(block=1, at=0.0, pay={}, pot=1.0)
    for period in (FIRST + 2, FIRST + 10, FIRST + 29, FIRST + 40):
        native = _native_weights(refs, period, fixed_share=0.10)
        expected = rc.expected_alpha(shares, [epoch], [period])
        assert set(expected) == set(native) and ("5D" in native) == (period > FIRST + 2)
        for hotkey, weight in native.items():
            assert expected[hotkey] == pytest.approx(weight, abs=1e-12)


def test_a_chain_paying_the_fixed_share_reconciles_to_1e_8_alpha():
    refs = _refs()
    shares = [*ob.build_ledger(refs, ceilings=CEILINGS).shares, *_fixed_shares(refs, 0.10)]
    epochs = _epochs(refs, lag=1, first_period=FIRST + 26, count=30, fixed_share=0.10)
    result = rc.reconcile(shares, epochs, start=epochs[0].at, end=epochs[-1].at + 1, lag_epochs=1,
                          earliest_entry=FIRST + 1)
    assert result["criterion"]["pass"] is True and result["criterion"]["hotkeys_checked"] == 4
    for row in result["hotkeys"]:
        assert abs(row["gap_alpha"]) < 1e-8
    # Without the fixed share's shares, the same chain does not reconcile.
    bare = rc.reconcile(ob.build_ledger(refs, ceilings=CEILINGS).shares, epochs, start=epochs[0].at,
                        end=epochs[-1].at + 1, lag_epochs=1)
    assert bare["criterion"]["pass"] is False


def test_a_hotkey_paid_two_percent_short_fails_the_criterion_alone():
    refs = _refs()
    ledger = ob.build_ledger(refs, ceilings=CEILINGS)
    epochs = _epochs(refs, lag=1, first_period=FIRST + 26, count=30, skew={"5B": 0.98})
    result = rc.reconcile(ledger.shares, epochs, start=epochs[0].at, end=epochs[-1].at + 1, lag_epochs=1)
    rows = {row["hotkey"]: row for row in result["hotkeys"]}
    assert rows["5B"]["within"] is False and rows["5B"]["gap"] == pytest.approx(-0.02, abs=1e-6)
    assert rows["5A"]["within"] is True and rows["5C"]["within"] is True
    assert result["criterion"]["pass"] is False and result["criterion"]["hotkeys_within"] == 2


def test_the_wrong_lag_shows_as_a_gap_and_the_fit_names_the_right_one():
    refs = _refs()
    ledger = ob.build_ledger(refs, ceilings=CEILINGS)
    epochs = _epochs(refs, lag=2, first_period=FIRST + 26, count=30)
    wrong = rc.reconcile(ledger.shares, epochs, start=epochs[0].at, end=epochs[-1].at + 1, lag_epochs=0)
    assert wrong["criterion"]["pass"] is False
    fit = wrong["lag_fit"]
    assert min(fit, key=lambda lag: fit[lag]) == "2"


def test_pay_no_obligation_explains_is_counted_apart_and_hotkeys_below_the_floor_are_not_checked():
    refs = _refs()
    ledger = ob.build_ledger(refs, ceilings=CEILINGS)
    epochs = _epochs(refs, lag=1, first_period=FIRST + 26, count=10)
    epochs[3] = rc.EpochPay(block=epochs[3].block, at=epochs[3].at, pay={**epochs[3].pay, "5Stranger": 0.5})
    result = rc.reconcile(ledger.shares, epochs, start=epochs[0].at, end=epochs[-1].at + 1, lag_epochs=1,
                          min_alpha=10**6)
    assert result["totals"]["onchain_unscheduled_alpha"] == pytest.approx(0.5)
    stranger = next(row for row in result["hotkeys"] if row["hotkey"] == "5Stranger")
    assert stranger["gap"] is None and stranger["checked"] is False
    assert result["criterion"]["hotkeys_checked"] == 0 and result["criterion"]["pass"] is False


def test_a_window_reaching_past_the_history_read_says_so():
    refs = _refs()
    ledger = ob.build_ledger(refs, ceilings=CEILINGS)
    epochs = _epochs(refs, lag=1, first_period=FIRST + 5, count=5)
    result = rc.reconcile(ledger.shares, epochs, start=epochs[0].at, end=epochs[-1].at + 1, lag_epochs=1,
                          earliest_entry=FIRST + 1)
    assert result["window"]["history_too_short"] is True and result["criterion"]["pass"] is False


def test_an_emission_drift_from_the_orders_frozen_rate_is_not_a_gap():
    refs = _refs()
    ledger = ob.build_ledger(refs, ceilings=CEILINGS)
    # The chain's pot is 2.4 % under the rate the order froze: what it paid still matches what it settled.
    epochs = _epochs(refs, lag=1, first_period=FIRST + 26, count=30, pot=E * 0.976)
    result = rc.reconcile(ledger.shares, epochs, start=epochs[0].at, end=epochs[-1].at + 1, lag_epochs=1)
    assert result["criterion"]["pass"] is True


def test_collector_rail_tasks_and_the_collector_are_left_out():
    refs = _refs()
    ledger = ob.build_ledger(refs, ceilings=CEILINGS)
    epochs = _epochs(refs, lag=1, first_period=FIRST + 26, count=10)
    epochs[0] = rc.EpochPay(block=epochs[0].block, at=epochs[0].at, pay={**epochs[0].pay, "5Collector": 3.0},
                            pot=epochs[0].pot)
    result = rc.reconcile(ledger.shares, epochs, start=epochs[0].at, end=epochs[-1].at + 1, lag_epochs=1,
                          exclude_tasks=[TASK], exclude_hotkeys=["5Collector"])
    # The task the weights do not pay is expected nothing; the collector is not a miner.
    assert all(row["expected_alpha"] == 0 for row in result["hotkeys"])
    assert "5Collector" not in {row["hotkey"] for row in result["hotkeys"]}
    assert result["totals"]["excluded_hotkeys_alpha"] == {"5Collector": 3.0}
    assert result["window"]["excluded_tasks"] == [TASK]


def test_epochs_outside_the_window_are_left_out():
    epochs = [rc.EpochPay(block=1, at=100.0, pay={"h": 1.0}), rc.EpochPay(block=2, at=200.0, pay={"h": 2.0}),
              rc.EpochPay(block=3, at=300.0, pay={"h": 4.0})]
    result = rc.reconcile([], epochs, start=150.0, end=300.0)
    assert result["window"]["epochs"] == 1 and result["totals"]["onchain_alpha"] == 2.0
    with pytest.raises(ValueError):
        rc.reconcile([], epochs, start=0.0, end=1.0, lag_epochs=-1)


# -- the fix wave: activation, the clamp's overflow lists, the report ----------------------


def _big_refs():
    """Thirty periods of one task paying nearly the whole pool: the clamp to 1 - FIXED_SHARE cuts it."""
    refs = []
    for i in range(30):
        work = FIRST + i
        rewards = {"5A": 0.5, "5B": 0.45 if i < 20 else 0.42}
        tokens = {"5A": 1000, "5B": 3000, "5D": 500}
        doc = {"task_id": TASK, "work_period": work, "rewards_by_hotkey": rewards, "cap": 1.0, "budget": 1.0,
               "max_price_per_token": 1e-3, "tokens": 4500, "tokens_by_hotkey": tokens,
               "token_weight": {"checkpoint": f"{CHECKPOINT[0]}@{CHECKPOINT[1]}", "weight": 0.35,
                                "table_version": 2},
               "weighted_tokens_by_hotkey": {hk: v * 0.35 for hk, v in tokens.items()}}
        refs.append(ob.ArchiveRef(task_id=TASK, work_period=work, entry_period=work + 1, document=doc,
                                  settled_at=cp.period_end(work) + 500))
    return refs


def test_the_clamp_is_credited_from_the_overflow_lists(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock, patch

    refs, entry, cuts = _big_refs(), _entry(cap=1.0), {}
    shares = [*ob.build_ledger(refs).shares, *_fixed_shares(refs, 0.10, entry)]
    epochs = _epochs(refs, lag=1, first_period=FIRST + 26, count=30, fixed_share=0.10, entry=entry, cuts=cuts)
    assert any(sum(cut.values()) > 0.01 for cut in cuts.values())
    # The weight setter's own lists, as files.
    monkeypatch.setenv("RELIQUARY_STATE_DIR", str(tmp_path))
    emission = AsyncMock(return_value={"miner_alpha_per_block": 1.0})
    with patch("reliquary.validator.weight_only.chain.miner_alpha_per_block", new=emission):
        for n, (period, cut) in enumerate(sorted(cuts.items())):
            asyncio.run(WeightOnlyValidator._record_overflow(object(), 10_000 + n, cut, submitted=True,
                                                             weight_period=period))
    loaded, read = rc.load_overflow(tmp_path / "weight-overflow")
    assert read["lists"] == len(cuts) and read["markers"] == 0
    window = {"start": epochs[0].at, "end": epochs[-1].at + 1, "lag_epochs": 1}
    credited = rc.reconcile(shares, epochs, **window, cuts=loaded)
    assert credited["criterion"]["pass"] is True
    assert all(abs(row["gap_alpha"]) < 1e-8 for row in credited["hotkeys"])
    # Without them the clamp is not modelled: the hotkeys it cut show a gap.
    bare = rc.reconcile(shares, epochs, **window)
    assert bare["criterion"]["pass"] is False


def test_a_marker_carries_the_previous_list_forward(tmp_path):
    import json

    directory = tmp_path / "weight-overflow"
    directory.mkdir()
    docs = [{"epoch_block": 100, "submitted": True, "weight_period": 7, "hotkeys": {"a": {"pool_share": 0.2}}},
            {"epoch_block": 461, "submitted": False, "previous_vector_stands": True, "weight_period": 8},
            {"epoch_block": 822, "submitted": True, "weight_period": 9, "hotkeys": {}}]
    for doc in docs:
        (directory / f"{doc['epoch_block']}.json").write_text(json.dumps(doc))
    cuts, read = rc.load_overflow(directory)
    assert cuts == {7: {"a": 0.2}, 8: {"a": 0.2}, 9: {}}
    assert read["lists"] == 2 and read["markers"] == 1


def test_the_fixed_share_counts_only_from_the_epochs_paying_its_activation():
    refs = _refs()
    shares = [*ob.build_ledger(refs, ceilings=CEILINGS).shares, *_fixed_shares(refs, 0.10)]
    # Epoch blocks 1000 + 360 k; the weight-set of epoch 12 is the first with the share on.
    epochs = _epochs(refs, lag=1, first_period=FIRST + 26, count=30, fixed_share=0.10, fixed_from_k=12)
    activation = epochs[12].block
    assert rc.fixed_share_epochs(epochs, activation, lag_epochs=1) == [k - 1 >= 12 for k in range(30)]
    assert rc.fixed_share_epochs(epochs, None, lag_epochs=1) == [False] * 30
    window = {"start": epochs[0].at, "end": epochs[-1].at + 1, "lag_epochs": 1}
    result = rc.reconcile(shares, epochs, **window, fixed_share_from_block=activation)
    assert result["criterion"]["pass"] is True
    assert all(abs(row["gap_alpha"]) < 1e-8 for row in result["hotkeys"])
    assert rc.reconcile(shares, epochs, **window)["criterion"]["pass"] is False


def _write_archives(root, refs):
    import json

    for ref in refs:
        path = root / ref.task_id / f"{ref.work_period:010d}-{ref.entry_period:010d}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({**ref.document, "settled_at": ref.settled_at}))


def test_ledger_report_chain_reconciles_the_fixed_share(tmp_path, monkeypatch):
    """``reliquary ledger report --chain``: the fixed share's split from the same archives, by the weight setter's
    own function, joins the shares; without --overflow-dir the clamp is said to be left out."""
    from datetime import datetime, timedelta, timezone
    from unittest.mock import AsyncMock

    import reliquary.constants as C
    from reliquary.infrastructure import task_registry_store
    from reliquary.ledger import cli, sources

    refs = _refs()
    epochs = _epochs(refs, lag=1, first_period=FIRST + 26, count=30, fixed_share=0.10)
    _write_archives(tmp_path / "archives", refs)
    monkeypatch.setattr(C, "FIXED_SHARE_ACTIVATION_BLOCK", 1)
    monkeypatch.setattr(task_registry_store, "read_registry", AsyncMock(return_value=({TASK: _entry()}, "e")))

    # Read once: every fifth archive predates the frozen weights.
    monkeypatch.setattr(task_registry_store, "read_token_weights", AsyncMock(return_value=_table()))
    monkeypatch.setattr(cli, "_subtensor", AsyncMock(return_value=object()))
    monkeypatch.setattr(sources, "read_epoch_pays", AsyncMock(return_value=(
        epochs, {"commit_reveal": True, "commit_reveal_period": 1})))
    monkeypatch.setattr(sources, "chain_alpha_per_period", AsyncMock(return_value=E))
    monkeypatch.setattr("reliquary.infrastructure.chain.close_subtensor", AsyncMock(return_value=None))
    monkeypatch.setattr("reliquary.infrastructure.corpus_job_store.read_job", AsyncMock(return_value=(
        SimpleNamespace(checkpoint_repo=CHECKPOINT[0], checkpoint_revision=CHECKPOINT[1]), None)))
    last = datetime.fromtimestamp(epochs[-1].at, tz=timezone.utc).date() + timedelta(days=1)
    from reliquary.ledger.obligations import PayTerms

    async def report(overflow_dir=None):
        return await cli.collect_report(
            now=epochs[-1].at + 30 * 86_400, pay_day=last, terms=PayTerms(), archives=str(tmp_path / "archives"),
            prices="none", api="", pending=False, rate="frozen", fixed_rate=None, budgets={}, history_days=60,
            chain=True, network="x", netuid=81, window_days=5, lag_epochs=1, tolerance=0.01, min_alpha=0.0,
            first_seen={}, overflow_dir=overflow_dir)

    found, _ = asyncio.run(report())
    recon = found["reconciliation"]
    assert recon["criterion"]["pass"] is True and recon["criterion"]["hotkeys_checked"] == 4
    assert all(abs(row["gap_alpha"]) < 1e-8 for row in recon["hotkeys"])
    assert "NOT modelled" in recon["fixed_share"]["note"]
    (tmp_path / "overflow").mkdir()
    credited, _ = asyncio.run(report(tmp_path / "overflow"))
    assert credited["reconciliation"]["fixed_share"]["overflow"]["lists"] == 0
    # Off (no activation block): no fixed share in the schedule, and the same chain does not reconcile.
    monkeypatch.setattr(C, "FIXED_SHARE_ACTIVATION_BLOCK", None)
    off, _ = asyncio.run(report())
    assert off["reconciliation"]["criterion"]["pass"] is False
    assert off["reconciliation"]["fixed_share"]["activation_block"] is None


def _table():
    from reliquary.shared.token_weights import TokenWeights, with_weight

    table = with_weight(TokenWeights(), "Qwen/Qwen3.8-27B-FP8@" + "a" * 40, 1.0, reference=True)
    return with_weight(table, f"{CHECKPOINT[0]}@{CHECKPOINT[1]}", 0.35)


def test_the_epoch_a_weight_set_pays_is_keyed_by_number_not_list_position():
    # Epochs 361 blocks apart, epoch 5 missing from the read: epoch 6 pays epoch 4's weight-set at lag 2.
    epochs = [rc.EpochPay(block=10_000 + 361 * n, at=float(n), pay={}) for n in range(10) if n != 5]
    activation = 10_000 + 361 * 4
    got = rc.fixed_share_epochs(epochs, activation, lag_epochs=2)
    numbers = [n for n in range(10) if n != 5]
    assert got == [n - 2 >= 4 for n in numbers]
