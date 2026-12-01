"""Settling a period-settled corpus task: dated by arrival, paid once a period closes."""

from __future__ import annotations

import asyncio

import pytest

from reliquary.infrastructure.corpus_period_store import parse_key, period_archive_key
from reliquary.validator import corpus_periods as cp
from reliquary.validator.corpus_period_settlement import CorpusPeriodSettler

GENESIS = 1_000_000.0
P = cp.PERIOD_SECONDS


def at(period, offset=10.0):
    return GENESIS + period * P + offset


class Records:
    def __init__(self):
        self.verdicts, self.voided, self.state, self.writes = {}, set(), {}, 0

    async def list_verdict_ids(self, job_id):
        return sorted(self.verdicts)

    async def read_verdict(self, job_id, sid):
        return self.verdicts.get(sid)

    async def list_voided_ids(self, job_id):
        return sorted(self.voided)

    async def read_settlement(self, job_id):
        return dict(self.state), "etag"

    async def write_settlement(self, job_id, state, etag):
        self.writes += 1
        self.state = dict(state)
        return "etag"


class Archives:
    def __init__(self, fail_once=False):
        self.docs, self.fail_once = {}, fail_once

    async def write(self, task_id, work, entry, document):
        if self.fail_once:
            self.fail_once = False
            raise ConnectionError("lost")
        assert (work, entry) not in self.docs, "an archive is never overwritten"
        self.docs[(work, entry)] = document

    async def read(self, task_id, work, entry):
        return self.docs.get((work, entry))

    async def list(self, task_id):
        return sorted(self.docs)


def verdict(sid, hotkey, tokens, received, passed=True):
    return {"submission_id": sid, "hotkey": hotkey, "token_count": tokens,
            "passed": passed, "received_at": received, "audited_at": received + 9000}


def settler(records, archives, now, oldest=None, cap=0.1, collector_from=None):
    return CorpusPeriodSettler(task_id="eval-x", job_id="eval-x", cap=cap, records=records,
                               archives=archives, oldest_pending=lambda: oldest, collector_from=collector_from,
                               genesis=lambda: GENESIS, clock=lambda: now)


def test_each_closed_period_is_paid_its_own_cap_by_its_own_tokens():
    records, archives = Records(), Archives()
    records.verdicts = {
        "a1": verdict("a1", "a", 300, at(3)), "b1": verdict("b1", "b", 100, at(3)),
        "a2": verdict("a2", "a", 50, at(4)),
        "c5": verdict("c5", "c", 10, at(5)),  # period 5 is still open
    }
    # Now in period 5, nothing pending: periods up to 4 are closed.
    assert asyncio.run(settler(records, archives, at(5, 1000)).settle_once()) == 4
    # Both enter the next period: a backlog is paid back at once, up to
    # CATCHUP_ENTRIES archives a period.
    assert set(archives.docs) == {(3, 6), (4, 6)}
    assert archives.docs[(3, 6)]["rewards_by_hotkey"] == {"a": pytest.approx(0.075),
                                                          "b": pytest.approx(0.025)}
    assert archives.docs[(4, 6)]["rewards_by_hotkey"] == {"a": pytest.approx(0.1)}
    assert sorted(records.state["settled"]) == ["a1", "a2", "b1"]
    assert records.state["totals"]["verified_tokens"] == 450


def test_an_audit_backlog_does_not_merge_two_periods():
    """Verdicts of periods 3 and 4 written in the same instant: two archives,
    each paid its own cap, not one cap for both."""
    records, archives = Records(), Archives()
    records.verdicts = {"x": verdict("x", "a", 10, at(3)), "y": verdict("y", "b", 10, at(4))}
    asyncio.run(settler(records, archives, at(9)).settle_once())
    assert sum(sum(d["rewards_by_hotkey"].values()) for d in archives.docs.values()) == \
        pytest.approx(0.2)


def test_a_period_with_an_undecided_submission_waits():
    records, archives = Records(), Archives()
    records.verdicts = {"a": verdict("a", "a", 10, at(2)), "b": verdict("b", "b", 10, at(3))}
    # Something received in period 3 is still being audited.
    asyncio.run(settler(records, archives, at(6), oldest=at(3, 500)).settle_once())
    assert set(archives.docs) == {(2, 7)}
    assert records.state["settled"] == ["a"]


def test_nothing_is_settled_while_the_auditor_cannot_tell():
    records, archives = Records(), Archives()
    records.verdicts = {"a": verdict("a", "a", 10, at(2))}

    def unseeded():
        raise LookupError("not seeded")

    s = CorpusPeriodSettler(task_id="t", job_id="t", cap=0.1, records=records,
                            archives=archives, oldest_pending=unseeded,
                            genesis=lambda: GENESIS, clock=lambda: at(9))
    assert asyncio.run(s.settle_once()) is None and archives.docs == {}


def test_a_period_with_nothing_payable_burns_and_is_never_reconsidered():
    records, archives = Records(), Archives()
    records.verdicts = {"a": verdict("a", "a", 10, at(2), passed=False)}
    records.voided = set()
    asyncio.run(settler(records, archives, at(9)).settle_once())
    assert archives.docs == {} and records.state["settled"] == ["a"]


def test_a_voided_pass_is_settled_unpaid():
    records, archives = Records(), Archives()
    records.verdicts = {"a": verdict("a", "a", 10, at(2)), "b": verdict("b", "b", 30, at(2))}
    records.voided = {"b"}
    asyncio.run(settler(records, archives, at(9)).settle_once())
    assert archives.docs[(2, 10)]["rewards_by_hotkey"] == {"a": pytest.approx(0.1)}


def test_a_crash_after_choosing_pays_once():
    records, archives = Records(), Archives(fail_once=True)
    records.verdicts = {"a": verdict("a", "a", 10, at(2))}
    with pytest.raises(ConnectionError):
        asyncio.run(settler(records, archives, at(9)).settle_once())
    assert records.state["pending"]["work_period"] == 2
    # Restarted in period 15: the weight-sets of 10..15 never saw it, so it enters
    # at 16 instead, whole, rather than at 10 with most of its pay decayed away.
    assert asyncio.run(settler(records, archives, at(15)).settle_once()) == 2
    assert set(archives.docs) == {(2, 16)} and records.state["pending"] is None


@pytest.mark.parametrize(("start", "expected"), [(None, None), (2, "collector"), (3, "native")])
def test_period_rail_survives_a_publication_restart(start, expected):
    records, archives = Records(), Archives(fail_once=True)
    records.verdicts = {"a": verdict("a", "a", 10, at(2))}
    with pytest.raises(ConnectionError):
        asyncio.run(settler(records, archives, at(9), collector_from=start).settle_once())
    assert records.state["pending"].get("payout_rail") == expected
    asyncio.run(settler(records, archives, at(15)).settle_once())
    assert archives.docs[(2, 16)].get("payout_rail") == expected


def test_a_crash_after_the_write_does_not_write_again():
    records, archives = Records(), Archives()
    records.verdicts = {"a": verdict("a", "a", 10, at(2))}
    s = settler(records, archives, at(9))

    async def crash_after_write():
        original = records.write_settlement
        calls = []

        async def flaky(job_id, state, etag):
            calls.append(state)
            if state.get("pending") is None and len(calls) > 1:
                raise ConnectionError("lost after the archive")
            return await original(job_id, state, etag)

        records.write_settlement = flaky
        with pytest.raises(ConnectionError):
            await s.settle_once()
        records.write_settlement = original

    asyncio.run(crash_after_write())
    assert set(archives.docs) == {(2, 10)} and records.state["pending"] is not None
    asyncio.run(settler(records, archives, at(14)).settle_once())
    assert set(archives.docs) == {(2, 10)} and records.state["pending"] is None


def test_a_backlog_enters_a_few_archives_a_period():
    records, archives = Records(), Archives()
    records.verdicts = {f"v{p}": verdict(f"v{p}", "a", 10, at(p)) for p in range(2, 8)}
    asyncio.run(settler(records, archives, at(9)).settle_once())
    k = cp.CATCHUP_ENTRIES
    assert sorted(entry for _, entry in archives.docs) == sorted(
        10 + i // k for i in range(6))


def test_a_new_period_enters_beside_a_queue_not_behind_it():
    """A backlog queued one per period by an older settler (entries 10..20)
    does not hold the next period's pay: it enters as soon as there is room."""
    records, archives = Records(), Archives()
    for work, entry in zip(range(0, 11), range(10, 21)):
        archives.docs[(work, entry)] = {"rewards_by_hotkey": {"old": 0.1}}
    records.verdicts = {"n": verdict("n", "a", 10, at(11))}
    asyncio.run(settler(records, archives, at(12, 1000)).settle_once())
    assert (11, 13) in archives.docs


def test_a_window_settled_job_is_not_settled_by_period():
    records, archives = Records(), Archives()
    records.state = {"last_window": 45000, "settled": [], "pending": None}
    records.verdicts = {"a": verdict("a", "a", 10, at(2))}
    assert asyncio.run(settler(records, archives, at(9)).settle_once()) is None
    assert archives.docs == {}


def test_late_verdicts_of_a_paid_period_are_paid_against_its_whole_count():
    records, archives = Records(), Archives()
    records.verdicts = {"a": verdict("a", "a", 30, at(2))}
    asyncio.run(settler(records, archives, at(9)).settle_once())
    records.verdicts["b"] = verdict("b", "b", 10, at(2))
    asyncio.run(settler(records, archives, at(9, 3000)).settle_once())
    # Same settling period, its own entry: the first payees' archive is untouched.
    assert archives.docs[(2, 10)]["rewards_by_hotkey"] == {"a": pytest.approx(0.1)}
    assert archives.docs[(2, 11)]["rewards_by_hotkey"] == {"b": pytest.approx(0.1 * 10 / 40)}


def test_a_parked_records_late_verdict_is_paid_within_what_is_left_of_its_cap():
    """Owner, 2026-11-26: only an order's parked record, decided after its period closed without it, is paid within what
    is left of the cap (``capped``); any other late verdict keeps the whole-count pay above, in the same call too."""
    records, archives = Records(), Archives()
    records.verdicts = {"a": verdict("a", "a", 30, at(2))}
    asyncio.run(settler(records, archives, at(9)).settle_once())
    records.verdicts["p"] = verdict("p", "p", 10, at(2))       # the parked record, decided late
    records.verdicts["b"] = verdict("b", "b", 10, at(2))       # an ordinary late verdict
    late = CorpusPeriodSettler(task_id="eval-x", job_id="eval-x", cap=0.1, records=records, archives=archives,
                               oldest_pending=lambda: None, genesis=lambda: GENESIS, clock=lambda: at(9, 3000),
                               capped=lambda verdicts, period_of: {sid for sid in verdicts if sid == "p"})
    asyncio.run(late.settle_once())
    assert archives.docs[(2, 11)]["rewards_by_hotkey"] == {"b": pytest.approx(0.1 * 10 / 40)}
    assert "p" in records.state["settled"] and set(archives.docs) == {(2, 10), (2, 11)}   # its period paid its cap
    # With room left (a cap raised since), its share of the whole count, never past the cap.
    records.verdicts["q"] = verdict("q", "q", 400, at(2))
    raised = CorpusPeriodSettler(task_id="eval-x", job_id="eval-x", cap=0.2, records=records, archives=archives,
                                 oldest_pending=lambda: None, genesis=lambda: GENESIS, clock=lambda: at(9, 3500),
                                 capped=lambda verdicts, period_of: set(verdicts))
    asyncio.run(raised.settle_once())
    # Its share (0.2 x 400/440) is past what is left of the cap (0.2 - 0.1 - 0.025): it gets that, never more.
    assert archives.docs[(2, 12)]["rewards_by_hotkey"] == {"q": pytest.approx(0.2 - 0.1 - 0.1 * 10 / 40)}
    assert sum(v for doc in archives.docs.values() for v in doc["rewards_by_hotkey"].values()) == pytest.approx(0.2)


def test_a_parked_record_of_a_period_settled_for_the_first_time_is_paid_with_it():
    """Capped only when its period was settled before without it: one decided before its period's first settlement
    shares its cap with the others, whatever kept the period open meanwhile."""
    records, archives = Records(), Archives()
    records.verdicts = {"o": verdict("o", "o", 10, at(2)), "p": verdict("p", "p", 10, at(2))}
    first = CorpusPeriodSettler(task_id="eval-x", job_id="eval-x", cap=0.1, records=records, archives=archives,
                                oldest_pending=lambda: None, genesis=lambda: GENESIS, clock=lambda: at(9),
                                capped=lambda verdicts, period_of: {"p"} & set(verdicts))
    asyncio.run(first.settle_once())
    assert archives.docs[(2, 10)]["rewards_by_hotkey"] == {"o": pytest.approx(0.05), "p": pytest.approx(0.05)}


def test_a_periods_ordinary_late_verdicts_are_settled_before_its_capped_ones():
    """With room left under the cap, the ordinary late verdict takes its whole-count share first; the parked record
    gets what is left of the cap after it."""
    records, archives = Records(), Archives()
    records.verdicts = {"a": verdict("a", "a", 30, at(2))}
    asyncio.run(settler(records, archives, at(9)).settle_once())            # cap 0.1, paid in full
    records.verdicts["p"] = verdict("p", "p", 10, at(2))
    records.verdicts["b"] = verdict("b", "b", 10, at(2))
    late = CorpusPeriodSettler(task_id="eval-x", job_id="eval-x", cap=0.2, records=records, archives=archives,
                               oldest_pending=lambda: None, genesis=lambda: GENESIS, clock=lambda: at(9, 3000),
                               capped=lambda verdicts, period_of: {"p"} & set(verdicts))
    asyncio.run(late.settle_once())
    paid = {hk: v for doc in archives.docs.values() for hk, v in doc["rewards_by_hotkey"].items()}
    assert paid["b"] == pytest.approx(0.2 * 10 / 40)
    assert paid["p"] == pytest.approx(min(0.2 * 10 / 50, 0.2 - 0.1 - 0.2 * 10 / 40))


def test_parked_and_held_late_verdicts_stay_within_the_cap_and_ordinary_late_ones_keep_their_pay():
    """Owner, 2026-11-26: a parked record decided late and the verdicts its stake hold kept back are paid within what is
    left of the cap, so the period never pays past it; any other late verdict keeps the whole-count pay."""
    records, archives = Records(), Archives()
    records.verdicts = {"a": verdict("a", "a", 30, at(2))}
    asyncio.run(settler(records, archives, at(9)).settle_once())            # cap 0.1, paid in full

    def with_hooks(now):
        return CorpusPeriodSettler(task_id="eval-x", job_id="eval-x", cap=0.1, records=records, archives=archives,
                                   oldest_pending=lambda: None, genesis=lambda: GENESIS, clock=lambda: now,
                                   capped=lambda verdicts, period_of: {"p", "z"} & set(verdicts))

    records.verdicts["p"] = verdict("p", "p", 10, at(2))                    # the parked record
    records.verdicts["z"] = verdict("z", "p", 20, at(2))                    # what its hold kept back
    asyncio.run(with_hooks(at(9, 3000)).settle_once())
    assert {"p", "z"} <= set(records.state["settled"])
    assert sum(v for doc in archives.docs.values() for v in doc["rewards_by_hotkey"].values()) == pytest.approx(0.1)
    records.verdicts["b"] = verdict("b", "b", 10, at(2))                    # an ordinary late verdict
    asyncio.run(with_hooks(at(9, 3500)).settle_once())
    assert {hk: v for doc in archives.docs.values() for hk, v in doc["rewards_by_hotkey"].items() if hk == "b"} \
        == {"b": pytest.approx(0.1 * 10 / 40)}


def test_an_old_verdict_without_arrival_is_dated_by_its_audit():
    records, archives = Records(), Archives()
    old = verdict("a", "a", 10, at(2))
    del old["received_at"]
    old["audited_at"] = at(4)
    records.verdicts = {"a": old}
    asyncio.run(settler(records, archives, at(9)).settle_once())
    assert set(archives.docs) == {(4, 10)}


def test_archive_keys_sort_and_parse():
    key = period_archive_key("eval-x", 12, 15)
    assert key == "reliquary/corpus-periods/eval-x/0000000012-0000000015.json.gz"
    assert parse_key(key) == (12, 15)
    with pytest.raises(ValueError):
        period_archive_key("eval-x", 12, 11)


def _debt_settler(records, archives, **kw):
    kw.setdefault("outstanding", lambda: ({}, at(9)))          # a job priced by contract
    return CorpusPeriodSettler(task_id="eval-x", job_id="eval-x", cap=0.1, records=records, archives=archives,
                               oldest_pending=lambda: None, genesis=lambda: GENESIS, clock=lambda: at(9), **kw)


def _leased(sid, hotkey, tokens, debit, **extra):
    return {**verdict(sid, hotkey, tokens, at(3)), "lease_price": 1e-6, "lease_debit": debit, **extra}


def test_archive_lists_debts_by_coldkey():
    records, archives = Records(), Archives()
    records.verdicts = {"a": _leased("a", "h1", 100, 0.01), "b": _leased("b", "h2", 100, 0.02),
                        "t": _leased("t", "h3", 100, 0.005, tail_twin=True),
                        "z": _leased("z", "h4", 100, 0.0)}
    coldkeys = {"h1": "ck", "h2": "ck", "h3": "other"}
    asyncio.run(_debt_settler(records, archives, operator_of=coldkeys.get, emission=1000.0).settle_once())
    debts = next(iter(archives.docs.values()))["debts_by_coldkey"]
    assert debts == {"coldkey:ck": {"alpha": pytest.approx(30.0), "task_id": "eval-x", "hotkeys": ["h1", "h2"]},
                     "coldkey:other": {"alpha": pytest.approx(5.0), "task_id": "eval-x", "hotkeys": ["h3"]}}


def test_archive_lists_pool_share_without_an_emission():
    records, archives = Records(), Archives()
    records.verdicts = {"a": _leased("a", "h1", 100, 0.01)}
    asyncio.run(_debt_settler(records, archives).settle_once())
    assert next(iter(archives.docs.values()))["debts_by_coldkey"] == {
        "hotkey:h1": {"share": pytest.approx(0.01), "unit": "pool_share", "task_id": "eval-x", "hotkeys": ["h1"]}}


@pytest.mark.parametrize("observed", [{}, None])
def test_archive_distinguishes_zero_debt_from_an_unavailable_balance(observed):
    records, archives = Records(), Archives()
    records.verdicts = {"a": _leased("a", "h1", 100, 0.0), "b": verdict("b", "h2", 50, at(3))}
    snapshot = None if observed is None else (observed, at(8))
    asyncio.run(_debt_settler(records, archives, emission=1000.0, outstanding=lambda: snapshot).settle_once())
    doc = next(iter(archives.docs.values()))
    assert "debts_by_coldkey" not in doc
    assert doc["pricing"] == "contract"
    if observed is None:
        assert "outstanding_debts_by_coldkey" not in doc
        assert "outstanding_debts_observed_at" not in doc
    else:
        assert doc["outstanding_debts_by_coldkey"] == {}
        assert doc["outstanding_debts_observed_at"] == at(8)


def test_an_auction_job_archive_lists_no_debts():
    records, archives = Records(), Archives()
    records.verdicts = {"a": _leased("a", "h1", 100, 0.01)}
    asyncio.run(_debt_settler(records, archives, outstanding=None, emission=1000.0).settle_once())
    doc = next(iter(archives.docs.values()))
    assert "debts_by_coldkey" not in doc and "outstanding_debts_by_coldkey" not in doc


def test_archive_lists_outstanding_debts_apart_from_debts_taken():
    records, archives = Records(), Archives()
    records.verdicts = {"a": _leased("a", "h1", 100, 0.01)}
    owed = {"coldkey:ck": {"alpha": 7.0, "job_id": "eval-x", "hotkeys": ["h9"], "contracts": ["eval-x:h9:0"]}}
    asyncio.run(_debt_settler(records, archives, emission=1000.0, operator_of={"h1": "ck"}.get,
                              outstanding=lambda: (owed, at(8))).settle_once())
    doc = next(iter(archives.docs.values()))
    assert doc["outstanding_debts_by_coldkey"] == owed
    assert doc["debts_by_coldkey"] == {"coldkey:ck": {"alpha": pytest.approx(10.0), "task_id": "eval-x",
                                                      "hotkeys": ["h1"]}}


def test_archive_lists_tokens_by_hotkey():
    records, archives = Records(), Archives()
    records.verdicts = {"a": verdict("a", "h1", 100, at(3)), "b": verdict("b", "h1", 50, at(3)),
                        "c": verdict("c", "h2", 70, at(3)), "x": verdict("x", "h3", 90, at(3), passed=False),
                        "t": {**verdict("t", "h4", 40, at(3)), "tail_twin": True}}
    asyncio.run(settler(records, archives, at(9)).settle_once())
    assert next(iter(archives.docs.values()))["tokens_by_hotkey"] == {"h1": 150, "h2": 70}


def test_base_archive_pays_nothing_counts_tokens():
    records, archives = Records(), Archives()
    records.verdicts = {"a": {**verdict("a", "h1", 100, at(3)), "lease_price": 0.0, "lease_debit": 0.0},
                        "b": {**verdict("b", "h2", 60, at(3)), "lease_price": 0.0, "lease_debit": 0.0}}
    s = CorpusPeriodSettler(task_id="eval-x", job_id="eval-x", cap=0.0, records=records, archives=archives,
                            oldest_pending=lambda: None, genesis=lambda: GENESIS, clock=lambda: at(9), base=True)
    assert asyncio.run(s.settle_once()) == 3
    doc = next(iter(archives.docs.values()))
    assert not any(doc["rewards_by_hotkey"].values())
    assert doc["tokens_by_hotkey"] == {"h1": 100, "h2": 60}
    assert records.state["pending"] is None


def test_pending_written_by_older_binary_has_no_key():
    records, archives = Records(), Archives(fail_once=True)
    records.verdicts = {"a": verdict("a", "a", 10, at(2))}
    with pytest.raises(ConnectionError):
        asyncio.run(settler(records, archives, at(9)).settle_once())
    assert records.state["pending"]["tokens_by_hotkey"] == {"a": 10}
    del records.state["pending"]["tokens_by_hotkey"]
    asyncio.run(settler(records, archives, at(15)).settle_once())
    doc = next(iter(archives.docs.values()))
    assert "tokens_by_hotkey" not in doc and doc["tokens"] == 10


# -- the fixed share's inputs, frozen at settlement (ruling R24) ------------------------------------


_CHECKPOINT = "Org/Model-9B@" + "e" * 40


def _weighed_settler(records, archives, now, table, reads=None):
    """``table``: the table, an exception every read raises, or a list of either answered in turn."""
    answers = list(table) if isinstance(table, list) else None

    async def read():
        found = answers.pop(0) if answers is not None else table
        if reads is not None:
            reads.append(found)
        if isinstance(found, Exception):
            raise found
        return found

    s = CorpusPeriodSettler(task_id="eval-x", job_id="eval-x", cap=0.1, records=records, archives=archives,
                            oldest_pending=lambda: None, genesis=lambda: GENESIS, clock=lambda: now,
                            checkpoint=_CHECKPOINT, token_weights=read)
    s.weight_retry_seconds = 0.0
    return s


def _weights(**entries):
    from reliquary.shared.token_weights import TokenWeights, with_weight

    table = with_weight(TokenWeights(), "Qwen/Qwen3.8-27B-FP8@" + "a" * 40, 1.0, reference=True)
    for checkpoint, weight in entries.items():
        table = with_weight(table, checkpoint, weight)
    return table


def test_archive_freezes_its_weighted_tokens_and_the_weight_used():
    records, archives = Records(), Archives()
    records.verdicts = {"a": verdict("a", "h1", 100, at(3)), "b": verdict("b", "h2", 60, at(3))}
    asyncio.run(_weighed_settler(records, archives, at(9), _weights(**{_CHECKPOINT: 0.35})).settle_once())
    doc = next(iter(archives.docs.values()))
    assert doc["token_weight"] == {"checkpoint": _CHECKPOINT, "weight": 0.35, "table_version": 2}
    assert doc["weighted_tokens_by_hotkey"] == {"h1": pytest.approx(35.0), "h2": pytest.approx(21.0)}
    assert doc["tokens_by_hotkey"] == {"h1": 100, "h2": 60}


def test_a_checkpoint_without_a_table_entry_freezes_no_weighted_tokens():
    records, archives = Records(), Archives()
    records.verdicts = {"a": verdict("a", "h1", 100, at(3))}
    asyncio.run(_weighed_settler(records, archives, at(9), _weights()).settle_once())
    doc = next(iter(archives.docs.values()))
    assert doc["token_weight"] == {"checkpoint": _CHECKPOINT, "weight": None, "table_version": 1}
    assert "weighted_tokens_by_hotkey" not in doc


def test_a_table_read_is_retried_before_the_archive_is_frozen():
    records, archives, reads = Records(), Archives(), []
    records.verdicts = {"a": verdict("a", "h1", 100, at(3))}
    table = _weights(**{_CHECKPOINT: 0.35})
    asyncio.run(_weighed_settler(records, archives, at(9), [ConnectionError("r2"), table], reads).settle_once())
    doc = next(iter(archives.docs.values()))
    assert len(reads) == 2 and doc["token_weight"]["weight"] == 0.35


def test_an_unreadable_table_freezes_a_marker_and_a_later_table_never_weighs_the_archive():
    from types import SimpleNamespace

    from reliquary.validator.weight_only import WeightOnlyValidator

    records, archives, reads = Records(), Archives(), []
    records.verdicts = {"a": verdict("a", "h1", 100, at(3)), "b": verdict("b", "h2", 50, at(3))}
    asyncio.run(_weighed_settler(records, archives, at(9), ConnectionError("r2"), reads).settle_once())
    (work, entry), doc = next(iter(archives.docs.items()))
    assert len(reads) == 3
    assert doc["token_weight"] == {"checkpoint": _CHECKPOINT, "weight": None, "unreadable": True}
    assert "weighted_tokens_by_hotkey" not in doc and doc["tokens_by_hotkey"] == {"h1": 100, "h2": 50}

    # The weight setter, with the table readable again and weighing the checkpoint: the archive counts nothing.
    class _Listed:
        async def list(self, task_id):
            return [(w, e) for (w, e) in archives.docs]

        async def read(self, task_id, w, e):
            return archives.docs.get((w, e))

    async def no_jobs(job_id):
        raise AssertionError("a frozen archive never reads its job")

    declared = {"eval-x": SimpleNamespace(job_id="eval-x", params={"settlement": "period-ema-v1", "cap": 0.1})}
    split = asyncio.run(WeightOnlyValidator._fixed_share_split(
        declared, share=0.10, table=_weights(**{_CHECKPOINT: 0.35}), archives=_Listed(), jobs=no_jobs,
        now=GENESIS + entry * P + 60, genesis=GENESIS))
    assert split == []


def test_an_unweighed_checkpoint_is_logged_at_most_once_an_hour(monkeypatch):
    import reliquary.validator.corpus_period_settlement as settlement

    warned = []
    monkeypatch.setattr(settlement.logger, "warning", lambda *a, **k: warned.append(a))
    s = _weighed_settler(Records(), Archives(), at(9), _weights())
    clock = [at(9)]
    s._clock = lambda: clock[0]
    for step in (0, 60, 1800, 3700):
        clock[0] = at(9) + step
        assert asyncio.run(s._frozen_weight())["weight"] is None
    assert len([a for a in warned if "no token weight" in a[0]]) == 2


def test_the_frozen_weight_is_the_pendings_not_the_table_at_archive_time():
    # The archive write fails once; the table changes before the retry: the pending's weight is the one written.
    records, archives = Records(), Archives(fail_once=True)
    records.verdicts = {"a": verdict("a", "h1", 10, at(2))}
    with pytest.raises(ConnectionError):
        asyncio.run(_weighed_settler(records, archives, at(9), _weights(**{_CHECKPOINT: 0.35})).settle_once())
    asyncio.run(_weighed_settler(records, archives, at(15), _weights(**{_CHECKPOINT: 0.9})).settle_once())
    doc = next(iter(archives.docs.values()))
    assert doc["token_weight"]["weight"] == 0.35 and doc["weighted_tokens_by_hotkey"] == {"h1": pytest.approx(3.5)}


def test_frozen_weight_args_names_the_jobs_pinned_checkpoint_or_nothing():
    from types import SimpleNamespace

    import reliquary.validator.corpus_period_settlement as settlement

    pinned = SimpleNamespace(checkpoint_repo="Org/Model-9B", checkpoint_revision="e" * 40)
    assert settlement.frozen_weight_args(pinned) == {"checkpoint": _CHECKPOINT,
                                                     "token_weights": settlement._read_token_weights}
    for unpinned in (SimpleNamespace(), SimpleNamespace(checkpoint_repo="Org/Model-9B", checkpoint_revision=""),
                     SimpleNamespace(checkpoint_repo=None, checkpoint_revision="e" * 40)):
        assert settlement.frozen_weight_args(unpinned) == {}


# sha256 of the canonical archive a validator-wired settler writes (``frozen_weight_args``: the job's checkpoint,
# the published table): every production archive carries ``token_weight`` and ``weighted_tokens_by_hotkey`` from
# deploy on, the fixed share on or off, so its first active epochs split frozen data (R24). Pinned 2026-11-30.
WIRED_ARCHIVE_GOLDEN = "30700f5a889f5eb6086e3e124f1b7d5102bcab770cc0b98de8781b0ebd0d0f54"


def test_a_validator_wired_archive_freezes_its_weights_byte_for_byte(monkeypatch):
    import hashlib
    import json
    from types import SimpleNamespace

    import reliquary.validator.corpus_period_settlement as settlement

    table = _weights(**{_CHECKPOINT: 0.35})

    async def published():
        return table

    monkeypatch.setattr(settlement, "_read_token_weights", published)
    job = SimpleNamespace(checkpoint_repo="Org/Model-9B", checkpoint_revision="e" * 40)
    records, archives = Records(), Archives()
    records.verdicts = {"a": verdict("a", "h1", 100, at(3)), "b": verdict("b", "h2", 60, at(3)),
                        "c": verdict("c", "h3", 90, at(3), passed=False)}
    s = CorpusPeriodSettler(task_id="eval-x", job_id="eval-x", cap=0.1, records=records, archives=archives,
                            oldest_pending=lambda: None, genesis=lambda: GENESIS, clock=lambda: at(9),
                            **settlement.frozen_weight_args(job))
    asyncio.run(s.settle_once())
    doc = next(iter(archives.docs.values()))
    assert doc["token_weight"] == {"checkpoint": _CHECKPOINT, "weight": 0.35, "table_version": 2}
    assert doc["weighted_tokens_by_hotkey"] == {"h1": 35.0, "h2": 21.0}
    assert set(doc) == {"schema", "task_id", "job_id", "mechanism", "work_period", "entry_period",
                        "rewards_by_hotkey", "tokens", "verdicts", "cap", "tokens_by_hotkey",
                        "token_weight", "weighted_tokens_by_hotkey"}
    digest = hashlib.sha256(json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == WIRED_ARCHIVE_GOLDEN
