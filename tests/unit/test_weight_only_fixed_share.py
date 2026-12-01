"""The fixed share (design 2026-11-29 section 8): a reserve of every weight-set, split by the weighted output
tokens of the period archives entered in each period, every rail included, and replayed on the archives' own
schedule. The clamp scales the tasks to 1 - FIXED_SHARE and lists its cut for the manual payout; a period with no
tokens burns its share; the collector routes part of 1 - FIXED_SHARE - the tasks' total. Off (no activation
block), the vector is today's, float for float."""

from __future__ import annotations

import json
import struct
import sys
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from reliquary.shared.token_weights import TokenWeights, with_weight
from reliquary.validator import corpus_periods as cp
from reliquary.validator.weight_only import WeightOnlyValidator
from tests.unit.test_weight_only_payout_routing import COLLECTOR, _FakeWallet, _meta

GENESIS = cp.PERIOD_EPOCH
CURRENT = 40_000
NOW = cp.period_end(CURRENT - 1, GENESIS) + 60
REF = "Qwen/Qwen3.8-27B-FP8@" + "a" * 40
SMALL = "Qwen/Qwen3.5-9B@" + "b" * 40
UNWEIGHED = "Org/New@" + "c" * 40
TABLE = with_weight(with_weight(TokenWeights(), REF, 1.0, reference=True), SMALL, 0.4)
JOBS = {"job-big": SimpleNamespace(checkpoint_repo=REF.split("@")[0], checkpoint_revision="a" * 40),
        "job-small": SimpleNamespace(checkpoint_repo=SMALL.split("@")[0], checkpoint_revision="b" * 40),
        "job-new": SimpleNamespace(checkpoint_repo=UNWEIGHED.split("@")[0], checkpoint_revision="c" * 40)}


def _task(job_id, **params):
    return SimpleNamespace(job_id=job_id, params={"cap": 0.5, "settlement": cp.SETTLEMENT_PERIOD_EMA,
                                                  "min_incentive_share": 0.0, "min_incentive_ramp_start": 0.0,
                                                  **params})


class _Archives:
    def __init__(self, docs):
        self.docs = docs            # (task, work, entry) -> document
        self.reads = []

    async def list(self, task_id):
        return sorted((w, e) for t, w, e in self.docs if t == task_id)

    async def read(self, task_id, work, entry):
        self.reads.append((task_id, work, entry))
        return self.docs.get((task_id, work, entry))


async def _jobs(job_id):
    return JOBS.get(job_id)


async def _split(declared, docs, *, share=0.10, table=TABLE):
    return await WeightOnlyValidator._fixed_share_split(declared, share=share, table=table, archives=_Archives(docs),
                                                        jobs=_jobs, now=NOW, genesis=GENESIS)


async def test_the_split_weighs_each_hotkeys_tokens_by_its_jobs_checkpoint():
    declared = {"big": _task("job-big"), "small": _task("job-small")}
    docs = {("big", CURRENT - 2, CURRENT - 1): {"rewards_by_hotkey": {"a": 0.1}, "tokens_by_hotkey": {"a": 100}},
            ("small", CURRENT - 2, CURRENT - 1): {"rewards_by_hotkey": {}, "tokens_by_hotkey": {"a": 50, "b": 250}}}
    split = await _split(declared, docs)
    # a: 100 x 1.0 + 50 x 0.4 = 120; b: 250 x 0.4 = 100.
    assert split == [{"entry_period": CURRENT - 1,
                      "rewards_by_hotkey": {"a": pytest.approx(0.10 * 120 / 220), "b": pytest.approx(0.10 * 100 / 220)}}]


async def test_a_checkpoint_the_table_does_not_weigh_is_left_out_and_logged():
    declared = {"big": _task("job-big"), "new": _task("job-new"), "nojob": _task(None)}
    docs = {("big", 1, CURRENT): {"tokens_by_hotkey": {"a": 10}},
            ("new", 1, CURRENT): {"tokens_by_hotkey": {"b": 10**9}},
            ("nojob", 1, CURRENT): {"tokens_by_hotkey": {"c": 10**9}}}
    with patch("reliquary.validator.weight_only.logger") as logger:
        split = await _split(declared, docs)
    assert split == [{"entry_period": CURRENT, "rewards_by_hotkey": {"a": pytest.approx(0.10)}}]
    logged = " ".join(str(c.args[0]) % c.args[1:] for c in logger.error.call_args_list)
    assert UNWEIGHED in logged and "nojob" in logged


async def test_collector_rail_tokens_count():
    # The task is the collector's to pay from work period 5: its rewards get no weight, its tokens still split.
    declared = {"paid": _task("job-big", payout_rail="collector", payout_rail_from=5)}
    docs = {("paid", 5, CURRENT - 1): {"rewards_by_hotkey": {"a": 0.2}, "tokens_by_hotkey": {"a": 30, "b": 10}}}
    periods = await WeightOnlyValidator._period_weights(declared, archives=_Archives(docs), now=NOW, genesis=GENESIS)
    assert periods == {}
    split = await _split(declared, docs)
    assert split[0]["rewards_by_hotkey"] == {"a": pytest.approx(0.075), "b": pytest.approx(0.025)}


async def test_a_replaced_archive_counts_once_in_its_new_entry():
    declared = {"big": _task("job-big")}
    docs = {("big", 7, CURRENT - 3): {"tokens_by_hotkey": {"a": 10}, "replaces_entry_period": CURRENT - 1},
            ("big", 7, CURRENT - 1): {"tokens_by_hotkey": {"a": 10}}}
    split = await _split(declared, docs)
    assert [doc["entry_period"] for doc in split] == [CURRENT - 3]


async def test_empty_epoch_burns_fixed_share():
    declared = {"big": _task("job-big")}
    # Tokens entered two periods ago only; the periods since have none.
    docs = {("big", 1, CURRENT - 2): {"rewards_by_hotkey": {"a": 0.3}, "tokens_by_hotkey": {"a": 10}},
            ("big", 2, CURRENT): {"rewards_by_hotkey": {"a": 0.3}, "tokens_by_hotkey": {}}}
    split = await _split(declared, docs)
    assert [doc["entry_period"] for doc in split] == [CURRENT - 2]
    fixed = cp.replay(split, CURRENT)
    assert fixed == {"a": pytest.approx(0.10 * cp.PERIOD_ALPHA * (1 - cp.PERIOD_ALPHA) ** 2)}
    vector = await _vector({"a": 0.4}, fixed=fixed, hotkeys=("a",))
    # The tasks' 0.4 and what the fixed share pays reach "a"; the rest of the reserve burns, none is routed.
    assert vector == {10: pytest.approx(0.4 + fixed["a"]), 42: pytest.approx(0.6 - fixed["a"])}
    nothing = await _vector({"a": 0.4}, fixed=cp.replay([], CURRENT), hotkeys=("a",))
    assert nothing == {10: 0.4, 42: pytest.approx(0.6)}


def test_fixed_share_never_clamped():
    periods = {"t1": {"a": 0.8, "b": 0.4}, "t2": {"c": 0.3}}
    fixed = {"a": 0.02, "d": 0.07}
    out = WeightOnlyValidator._replay_ema([], floors={}, periods=periods, fixed=fixed, fixed_share=0.10,
                                          overflow={})
    tasks_scale = 0.9 / 1.5
    assert out == {"a": pytest.approx(0.8 * tasks_scale + 0.02), "b": pytest.approx(0.4 * tasks_scale),
                   "c": pytest.approx(0.3 * tasks_scale), "d": pytest.approx(0.07)}
    assert sum(out.values()) == pytest.approx(0.99)
    # Within 1 - FIXED_SHARE the tasks are untouched.
    small = WeightOnlyValidator._replay_ema([], floors={}, periods={"t1": {"a": 0.5}}, fixed=fixed, fixed_share=0.1)
    assert small == {"a": pytest.approx(0.52), "d": pytest.approx(0.07)}


def test_overflow_list_records_cut(tmp_path, monkeypatch):
    overflow: dict[str, float] = {}
    WeightOnlyValidator._replay_ema([], floors={}, periods={"t1": {"a": 0.8, "b": 0.4}, "t2": {"a": 0.3}},
                                    fixed={}, fixed_share=0.10, overflow=overflow)
    scale = 0.9 / 1.5
    assert overflow == {"a": pytest.approx(1.1 * (1 - scale)), "b": pytest.approx(0.4 * (1 - scale))}
    assert sum(overflow.values()) == pytest.approx(0.6)

    monkeypatch.setenv("RELIQUARY_STATE_DIR", str(tmp_path))
    emission = AsyncMock(return_value={"miner_alpha_per_block": 0.5})
    with patch("reliquary.validator.weight_only.chain.miner_alpha_per_block", new=emission):
        import asyncio

        path = asyncio.run(WeightOnlyValidator._record_overflow(object(), 7_200, overflow, submitted=True))
    document = json.loads((tmp_path / "weight-overflow" / "7200.json").read_text())
    assert path.endswith("weight-overflow/7200.json")
    per_epoch = 0.5 * cp.PERIOD_SECONDS / 12
    assert document["miner_alpha_per_epoch"] == per_epoch and document["epoch_block"] == 7_200
    assert document["hotkeys"]["a"] == {"pool_share": pytest.approx(0.44), "alpha": pytest.approx(0.44 * per_epoch)}
    assert document["pool_share"] == pytest.approx(0.6)


async def _vector(tasks, *, fixed, share=0.10, hotkeys=("alice",), tiers=(), payout=None, epoch=1_000):
    import reliquary.constants as C

    captured: dict[int, float] = {}

    async def capture(_subtensor, _wallet, _netuid, uids, weights):
        captured.update(zip(uids, weights))
        return True

    meta = _meta()
    meta.hotkeys = list(meta.hotkeys)
    for i, hk in enumerate(hotkeys):
        if hk != "alice":
            meta.hotkeys[i] = hk
    with ExitStack() as stack:
        stack.enter_context(patch.object(C, "UID_BURN", None))
        stack.enter_context(patch.object(C, "PAYOUT_HOTKEY", payout))
        stack.enter_context(patch.object(C, "PAYOUT_TIERS", tiers))
        stack.enter_context(patch("reliquary.validator.weight_only.chain.get_metagraph",
                                  new=AsyncMock(return_value=meta)))
        stack.enter_context(patch("reliquary.validator.weight_only.chain.set_weights", new=capture))
        wov = WeightOnlyValidator(wallet=_FakeWallet(), netuid=81)
        wov._active_submit_epoch = epoch
        assert await wov._submit_weights(MagicMock(), dict(tasks), fixed_weights=fixed, fixed_share=share) is True
    return captured


async def test_unpaid_share_with_fixed_share():
    # Tasks pay 0.4, the fixed share 0.08 of its 0.10: the collector's tier takes half of 1 - 0.10 - 0.4 = 0.5,
    # the burn the other half plus the fixed share's unpaid 0.02.
    vector = await _vector({"alice": 0.4}, fixed={"alice": 0.05, "5FReader": 0.03}, payout=COLLECTOR,
                           tiers=((1_000, 0.5),))
    assert vector == {10: pytest.approx(0.45), 237: pytest.approx(0.03), 77: pytest.approx(0.25),
                      42: pytest.approx(0.27)}
    assert sum(vector.values()) == pytest.approx(1.0, abs=1e-15)
    # A fixed share paid to a deregistered hotkey burns; it is never routed.
    gone = await _vector({"alice": 0.4}, fixed={"gone": 0.1}, payout=COLLECTOR, tiers=((1_000, 1.0),))
    assert gone == {10: 0.4, 77: pytest.approx(0.5), 42: pytest.approx(0.1)}


# -- off is today's vector ------------------------------------------------------------


PERIODS = {"t1": {"alice": 0.7, "5FReader": 0.6}}


async def _submitted(monkeypatch, *, activation, epoch=1_000, payout=None, tiers=(), docs=None, table=TABLE,
                     table_reader=None):
    """The vector ``submit_once`` sets with the fixed share's activation block at ``activation``. ``docs``: the
    period archives the real split reads (None: the split is empty)."""
    import reliquary.constants as C
    import reliquary.validator.weight_only as wov_mod

    declared = {"t1": _task("job-big")}
    captured: dict[int, float] = {}

    async def capture(_subtensor, _wallet, _netuid, uids, weights):
        captured.update(zip(uids, weights))
        return True

    async def periods(declared, **kw):
        return sys.modules[__name__].PERIODS

    async def no_table(**kw):
        raise AssertionError("off, the token weight table is never read")

    monkeypatch.setattr(C, "FIXED_SHARE_ACTIVATION_BLOCK", activation)
    monkeypatch.setattr(C, "UID_BURN", None)
    monkeypatch.setattr(C, "PAYOUT_HOTKEY", payout)
    monkeypatch.setattr(C, "PAYOUT_TIERS", tiers)
    monkeypatch.setattr(wov_mod.storage, "list_task_ids", AsyncMock(return_value=[]))
    monkeypatch.setattr(wov_mod, "read_registry", AsyncMock(return_value=(declared, "etag")))
    monkeypatch.setattr(wov_mod.chain, "get_subtensor", AsyncMock(return_value=object()))
    monkeypatch.setattr(wov_mod.chain, "close_subtensor", AsyncMock(return_value=None))
    monkeypatch.setattr(wov_mod.chain, "get_metagraph", AsyncMock(return_value=_meta()))
    monkeypatch.setattr(wov_mod.chain, "set_weights", capture)
    monkeypatch.setattr(wov_mod.chain, "miner_alpha_per_block", AsyncMock(return_value={"miner_alpha_per_block": 1.0}))
    from reliquary.infrastructure import task_registry_store

    monkeypatch.setattr(task_registry_store, "read_token_weights",
                        no_table if activation is None or epoch < activation
                        else table_reader or AsyncMock(return_value=table))
    monkeypatch.setattr("reliquary.validator.corpus_period_settlement._drand_genesis", lambda: GENESIS)
    wov = WeightOnlyValidator(wallet=_FakeWallet(), netuid=81)
    monkeypatch.setattr(wov, "_period_weights", periods, raising=False)
    if docs is None:
        monkeypatch.setattr(wov, "_fixed_share_split", AsyncMock(return_value=[]), raising=False)
    else:
        from reliquary.infrastructure import corpus_job_store, corpus_period_store

        monkeypatch.setattr(corpus_period_store, "R2PeriodArchives", lambda: _Archives(docs))
        monkeypatch.setattr(corpus_job_store, "read_job", AsyncMock(side_effect=lambda job_id: (JOBS.get(job_id), None)))
        monkeypatch.setattr(wov_mod, "time", SimpleNamespace(time=lambda: NOW))
    wov._active_submit_epoch = epoch
    assert await wov.submit_once() is True
    return captured


async def test_off_the_submitted_vector_is_todays_bit_for_bit(monkeypatch, tmp_path):
    monkeypatch.setenv("RELIQUARY_STATE_DIR", str(tmp_path))
    # Today's rule: the combined 1.3 rescaled to 1.0, the owner's UID takes what is left.
    total = 0.7 + 0.6
    a, r = 0.7 / total, 0.6 / total
    expected = {10: a, 237: r, 42: max(0.0, 1.0 - (0.0 + a + r))}
    expected = {uid: w for uid, w in expected.items() if uid != 42 or w > 0}
    for activation, epoch in ((None, 1_000), (5_000, 4_999)):
        got = await _submitted(monkeypatch, activation=activation, epoch=epoch)
        assert list(got) == list(expected)
        assert [struct.pack("<d", got[u]) for u in got] == [struct.pack("<d", expected[u]) for u in expected]
    assert not (tmp_path / "weight-overflow").exists()
    # On from its block: the tasks fit 0.9 and the cut is listed.
    on = await _submitted(monkeypatch, activation=1_000, epoch=1_000)
    assert on[10] == pytest.approx(0.7 / 1.3 * 0.9) and on[42] == pytest.approx(0.1)
    listed = json.loads((tmp_path / "weight-overflow" / "1000.json").read_text())
    assert listed["pool_share"] == pytest.approx(0.4)


def _todays_rule(tasks, *, collector_fraction=0.0):
    """A frozen copy of the vector before the fixed share (#598 included): the tasks rescaled to 1.0 when over it,
    the collector its fraction of 1 - the registered total, the owner's UID the rest."""
    total = sum(tasks.values())
    if total > 1.0:
        tasks = {hk: v / total for hk, v in tasks.items()}
    uid_of = {"alice": 10, "5FReader": 237}
    vector, registered = {}, 0.0
    for hk, w in tasks.items():
        vector[uid_of[hk]] = vector.get(uid_of[hk], 0.0) + w
        registered += w
    burn = max(0.0, 1.0 - registered)
    payout = 0.0
    if burn > 0:
        if collector_fraction:
            payout = burn * collector_fraction
            vector[77] = payout
        if burn - payout > 0:
            vector[42] = burn - payout
    return vector


async def test_off_with_a_collector_tier_the_vector_is_598s_bit_for_bit(monkeypatch, tmp_path):
    monkeypatch.setenv("RELIQUARY_STATE_DIR", str(tmp_path))
    tasks = {"alice": 0.35, "5FReader": 0.2}
    monkeypatch.setattr(sys.modules[__name__], "PERIODS", {"t1": tasks})
    expected = _todays_rule(tasks, collector_fraction=0.5)
    assert set(expected) == {10, 237, 77, 42}
    for activation, epoch in ((None, 1_000), (5_000, 4_999)):
        got = await _submitted(monkeypatch, activation=activation, epoch=epoch, payout=COLLECTOR,
                               tiers=((1_000, 0.5),))
        assert list(got) == list(expected)
        assert [struct.pack("<d", got[u]) for u in got] == [struct.pack("<d", expected[u]) for u in expected]


def _frozen(tokens, weight, checkpoint=SMALL, version=2):
    return {"tokens_by_hotkey": dict(tokens),
            "token_weight": {"checkpoint": checkpoint, "weight": weight, "table_version": version},
            **({} if weight is None else {"weighted_tokens_by_hotkey": {hk: v * weight for hk, v in tokens.items()}})}


async def test_on_submit_once_pays_the_split_of_the_archives(monkeypatch, tmp_path):
    monkeypatch.setenv("RELIQUARY_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(sys.modules[__name__], "PERIODS", {"t1": {"alice": 0.3}})
    docs = {("t1", 9, CURRENT): _frozen({"alice": 100, "5FReader": 300}, 0.4),
            ("t1", 8, CURRENT - 1): _frozen({"5FReader": 50}, 0.4)}
    got = await _submitted(monkeypatch, activation=1_000, epoch=1_000, payout=COLLECTOR, tiers=((1_000, 0.5),),
                           docs=docs)
    a = cp.PERIOD_ALPHA
    alice = 0.10 * 0.25 * a
    reader = 0.10 * 0.75 * a + 0.10 * a * (1 - a)
    assert got[10] == pytest.approx(0.3 + alice) and got[237] == pytest.approx(reader)
    # The collector takes half of 1 - 0.10 - 0.3; the burn the rest, the fixed share's unpaid part included.
    assert got[77] == pytest.approx(0.3)
    assert got[42] == pytest.approx(1.0 - 0.3 - alice - reader - 0.3)
    assert sum(got.values()) == pytest.approx(1.0, abs=1e-15)


async def test_a_later_table_change_does_not_alter_a_frozen_archives_split():
    declared = {"small": _task("job-small"), "big": _task("job-big")}
    docs = {("small", 1, CURRENT): _frozen({"a": 100}, 0.4), ("big", 1, CURRENT): _frozen({"b": 40}, 1.0, REF),
            ("big", 2, CURRENT - 1): _frozen({"c": 10**6}, None, REF)}

    async def no_jobs(job_id):
        raise AssertionError("a frozen archive never reads its job")

    async def split(table):
        return await WeightOnlyValidator._fixed_share_split(declared, share=0.10, table=table,
                                                            archives=_Archives(docs), jobs=no_jobs, now=NOW,
                                                            genesis=GENESIS)

    before = await split(TABLE)
    remeasured = with_weight(TABLE, SMALL, 0.9)
    assert await split(remeasured) == before == await split(TokenWeights())
    # a: 100 x 0.4 = 40, b: 40 x 1.0 = 40; c had no weight at settlement and counts nothing.
    assert before == [{"entry_period": CURRENT, "rewards_by_hotkey": {"a": pytest.approx(0.05),
                                                                      "b": pytest.approx(0.05)}}]


async def test_an_archive_from_before_frozen_weights_is_weighed_now_and_logged():
    declared = {"small": _task("job-small")}
    docs = {("small", 1, CURRENT): {"tokens_by_hotkey": {"a": 10}}}
    with patch("reliquary.validator.weight_only.logger") as logger:
        split = await _split(declared, docs)
    assert split == [{"entry_period": CURRENT, "rewards_by_hotkey": {"a": pytest.approx(0.10)}}]
    warned = " ".join(str(c.args[0]) % c.args[1:] for c in logger.warning.call_args_list)
    assert "before frozen weights" in warned


def test_the_shipped_fixed_share_is_off_and_ten_percent():
    import reliquary.constants as C

    assert C.FIXED_SHARE == 0.10 and C.FIXED_SHARE_ACTIVATION_BLOCK is None
    assert C.fixed_share_at(None, 10**9) == 0.0
    assert C.fixed_share_at(1_000, 999) == 0.0 and C.fixed_share_at(1_000, 1_000) == 0.10
    assert C.fixed_share_at(1_000, None) == 0.0


# -- the fix wave: lazy table, no epoch, markers ------------------------------------------


async def test_the_table_is_read_only_for_an_archive_without_frozen_weights():
    declared = {"small": _task("job-small"), "big": _task("job-big")}
    frozen = {("small", 1, CURRENT): _frozen({"a": 100}, 0.4)}
    reads = []

    async def reader():
        reads.append(1)
        return TABLE

    split = await WeightOnlyValidator._fixed_share_split(declared, share=0.10, table=reader,
                                                         archives=_Archives(frozen), jobs=_jobs, now=NOW,
                                                         genesis=GENESIS)
    assert reads == [] and split[0]["rewards_by_hotkey"] == {"a": pytest.approx(0.10)}
    # Two tasks with archives from before the key: one read.
    legacy = {**frozen, ("small", 2, CURRENT): {"tokens_by_hotkey": {"b": 100}},
              ("big", 2, CURRENT): {"tokens_by_hotkey": {"c": 40}}}
    await WeightOnlyValidator._fixed_share_split(declared, share=0.10, table=reader, archives=_Archives(legacy),
                                                 jobs=_jobs, now=NOW, genesis=GENESIS)
    assert reads == [1]


async def test_on_with_frozen_archives_the_weight_setter_never_reads_the_table(monkeypatch, tmp_path):
    monkeypatch.setenv("RELIQUARY_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(sys.modules[__name__], "PERIODS", {"t1": {"alice": 0.3}})
    docs = {("t1", 9, CURRENT): _frozen({"alice": 100, "5FReader": 300}, 0.4)}

    async def unreadable(**kw):
        raise OSError("the table is unreachable")

    got = await _submitted(monkeypatch, activation=1_000, epoch=1_000, docs=docs, table_reader=unreadable)
    assert got[237] == pytest.approx(0.10 * 0.75 * cp.PERIOD_ALPHA)


async def test_no_epoch_id_with_an_activation_block_abstains(monkeypatch):
    import reliquary.constants as C
    import reliquary.validator.weight_only as wov_mod

    registry = AsyncMock(side_effect=OSError("the registry, read after the guard"))
    monkeypatch.setattr(wov_mod, "read_registry", registry)
    monkeypatch.setattr(C, "FIXED_SHARE_ACTIVATION_BLOCK", 5_000)
    wov = WeightOnlyValidator(wallet=_FakeWallet(), netuid=81)
    assert wov._active_submit_epoch is None
    assert await wov.submit_once() is False and registry.await_count == 0
    # With an epoch, or with no activation block, it goes on (to the registry read).
    assert await wov.submit_once(epoch_id=6_000) is False and registry.await_count == 1
    monkeypatch.setattr(C, "FIXED_SHARE_ACTIVATION_BLOCK", None)
    assert await wov.submit_once() is False and registry.await_count == 2


async def test_an_active_epoch_without_a_new_vector_leaves_a_marker(monkeypatch, tmp_path):
    import asyncio

    import reliquary.constants as C
    import reliquary.validator.weight_only as wov_mod

    monkeypatch.setenv("RELIQUARY_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(C, "FIXED_SHARE_ACTIVATION_BLOCK", 1_000)
    blocks = iter([900, 1_900])

    async def current_block(_subtensor):
        try:
            return next(blocks)
        except StopIteration:
            raise asyncio.CancelledError from None

    monkeypatch.setattr(wov_mod.chain, "get_subtensor", AsyncMock(return_value=object()))
    monkeypatch.setattr(wov_mod.chain, "close_subtensor", AsyncMock(return_value=None))
    monkeypatch.setattr(wov_mod.chain, "get_current_block", current_block)
    monkeypatch.setattr(wov_mod.chain, "blocks_until_next_epoch", AsyncMock(return_value=10))
    monkeypatch.setattr("reliquary.signer.backend.weights_submission_wait_blocks", AsyncMock(return_value=0))
    monkeypatch.setattr(wov_mod.asyncio, "sleep", AsyncMock(return_value=None))
    outcomes = iter([False, RuntimeError("chain down")])

    async def submit_once():
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    wov = WeightOnlyValidator(wallet=_FakeWallet(), netuid=81)
    monkeypatch.setattr(wov, "submit_once", submit_once)
    monkeypatch.setattr(wov_mod.time, "time", lambda: NOW)
    monkeypatch.setattr("reliquary.validator.corpus_period_settlement._drand_genesis", lambda: GENESIS)
    with pytest.raises(asyncio.CancelledError):
        await wov.run()
    # Epoch 910 is before the activation block: no marker. Epoch 1910 abstained, then failed: one marker.
    directory = tmp_path / "weight-overflow"
    assert sorted(p.name for p in directory.iterdir()) == ["1910.json"]
    marker = json.loads((directory / "1910.json").read_text())
    assert marker == {"epoch_block": 1_910, "submitted": False, "previous_vector_stands": True,
                      "weight_period": CURRENT}


async def test_a_marker_names_the_period_of_the_failed_attempt(monkeypatch, tmp_path):
    import asyncio

    import reliquary.constants as C
    import reliquary.validator.weight_only as wov_mod

    monkeypatch.setenv("RELIQUARY_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(C, "FIXED_SHARE_ACTIVATION_BLOCK", 1_000)
    blocks = iter([1_900])

    async def current_block(_subtensor):
        try:
            return next(blocks)
        except StopIteration:
            raise asyncio.CancelledError from None

    # The attempt starts in CURRENT; by the time it has abstained the clock is three periods on.
    clock = iter([NOW])
    monkeypatch.setattr(wov_mod.time, "time", lambda: next(clock, NOW + 3 * cp.PERIOD_SECONDS))
    monkeypatch.setattr(wov_mod, "read_registry", AsyncMock(side_effect=OSError("registry unreadable")))
    monkeypatch.setattr(wov_mod.chain, "get_subtensor", AsyncMock(return_value=object()))
    monkeypatch.setattr(wov_mod.chain, "close_subtensor", AsyncMock(return_value=None))
    monkeypatch.setattr(wov_mod.chain, "get_current_block", current_block)
    monkeypatch.setattr(wov_mod.chain, "blocks_until_next_epoch", AsyncMock(return_value=10))
    monkeypatch.setattr("reliquary.signer.backend.weights_submission_wait_blocks", AsyncMock(return_value=0))
    monkeypatch.setattr(wov_mod.asyncio, "sleep", AsyncMock(return_value=None))
    monkeypatch.setattr("reliquary.validator.corpus_period_settlement._drand_genesis", lambda: GENESIS)
    wov = WeightOnlyValidator(wallet=_FakeWallet(), netuid=81)
    with pytest.raises(asyncio.CancelledError):
        await wov.run()
    marker = json.loads((tmp_path / "weight-overflow" / "1910.json").read_text())
    assert marker["previous_vector_stands"] is True and marker["weight_period"] == CURRENT
