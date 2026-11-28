"""The tail of a contract order (spec section 12): a prompt that lapses in the order's last TAIL_SHARE goes to the
two fastest reliable contracted miners at once; the first valid answer is delivered, the second, valid and on time,
is paid at its holder's price and never delivered, and the customer is billed once."""
from __future__ import annotations

import asyncio
import json
import random
import time
from types import SimpleNamespace

import pytest

from reliquary.corpus import order_contracts
from reliquary.corpus.draw_leases import DrawLeases, free_draw_slots
from reliquary.corpus.slots import SlotLedger
from tests.unit.contract_helpers import Clock, close_window, make_contracts
from tests.unit.test_corpus_service import _r2_client, fake_r2  # noqa: F401  (fixtures)
from tests.unit.test_draw_leases import _submit_as
from tests.unit.test_order_contracts_routes import _app, _ask, _contracts, _lease, _Records


def _tail_order(fake_r2, monkeypatch, *, tail_share=0.5, prompts=3,
                asks=(("5A", 0.3), ("5B", 0.2), ("5C", 0.1), ("5D", 0.4))):
    """A contract order of one-slot prompts, the asks contracted, the leases on the contracts' clock."""
    monkeypatch.setattr(order_contracts, "TAIL_SHARE", tail_share)
    clock = Clock(time.time())
    contracts = _contracts(clock, slots=16)
    records = _Records()
    client, routes = _app(fake_r2, contracts, records, prompts=prompts, slots=1)
    for hotkey, alpha in asks:
        assert _ask(client, hotkey, alpha)["accepted"] is True
    clock.now += 121
    # The leases run on their own clock: the contracts' pacing (no-shows, disappearances) stays out of these tests.
    return client, routes, contracts, records, Clock(clock.now)


def _book(routes):
    return routes.routers["swe-v1"].draw_leases["swe-v1"]


def _fill_two(client, routes, clock):
    """5A leases and fills two prompts: the order is in its tail (at TAIL_SHARE 0.5)."""
    for _ in range(2):
        lease = _lease(client, "5A")
        assert lease["leased"] is True, lease
        _book(routes)._clock = clock
        assert _submit_as(client, "5A", lease["prompt_index"], lease["slot"])["accepted"] is True


def _lapse(client, routes, clock, hotkey="5C"):
    """``hotkey`` leases a slot and lets it lapse; the lapsed slot."""
    lease = _lease(client, hotkey)
    assert lease["leased"] is True, lease
    book = _book(routes)
    book._clock = clock
    held = next(item for item in book.held_by(hotkey) if item.lease_id == lease["lease_id"])
    clock.now = held.expires_at + 1
    book.expire()
    return lease["prompt_index"], lease["slot"]


def _twin_leases(client, prompt, slot):
    """Each twin learns of its lease through the lease route."""
    for hotkey in ("5A", "5B"):
        answer = _lease(client, hotkey)
        assert answer["leased"] is True, answer
        assert (answer["prompt_index"], answer["slot"]) == (prompt, slot)


def test_lapse_in_tail_grants_two_twins(fake_r2, monkeypatch):
    client, routes, contracts, _, clock = _tail_order(fake_r2, monkeypatch)
    _fill_two(client, routes, clock)
    prompt, slot = _lapse(client, routes, clock)
    # Kept for its twins, held by no one until they ask: a third hotkey gets nothing.
    assert _book(routes).holders(prompt, slot) == []
    assert _lease(client, "5D")["reason"] == "no_free_slot"
    # The two fastest (no history: the same rate, then by hotkey), never the miner whose lease just lapsed.
    granted_at = clock.now + 30
    clock.now = granted_at
    answer = _lease(client, "5A")
    assert answer["leased"] is True and (answer["prompt_index"], answer["slot"]) == (prompt, slot)
    assert answer["detail"]["price_alpha_per_mtoken"] == pytest.approx(0.3)      # its own frozen price
    assert _lease(client, "5B")["detail"]["price_alpha_per_mtoken"] == pytest.approx(0.2)
    holders = _book(routes).holders(prompt, slot)
    assert sorted(lease.hotkey for lease in holders) == ["5A", "5B"] and all(lease.twin for lease in holders)
    # Its clock starts when it is handed out.
    assert all(lease.granted_at == granted_at for lease in holders)
    # The lapsed holder may not submit it; twins sit on top of the allowance.
    assert _submit_as(client, "5C", prompt, slot)["reason"] == "draw_slot_leased"
    assert "5B" not in _book(routes).counts()


def test_a_twin_learns_of_its_lease_in_a_submissions_answer(fake_r2, monkeypatch):
    client, routes, _, _, clock = _tail_order(fake_r2, monkeypatch, prompts=4)
    _fill_two(client, routes, clock)
    own = _lease(client, "5B")
    prompt, slot = _lapse(client, routes, clock)
    answer = _submit_as(client, "5B", own["prompt_index"], own["slot"])
    assert answer["accepted"] is True
    (twin,) = answer["detail"]["next_leases"]
    assert (twin["prompt_index"], twin["slot"]) == (prompt, slot)
    assert _book(routes).held("5B", prompt, slot).twin


def test_an_untaken_twin_is_never_charged(fake_r2, monkeypatch):
    client, routes, contracts, _, clock = _tail_order(fake_r2, monkeypatch)
    _fill_two(client, routes, clock)
    prompt, slot = _lapse(client, routes, clock)
    debt_before = dict(contracts._debt)
    _twin_leases(client, prompt, slot)
    clock.now = max(lease.expires_at for lease in _book(routes).holders(prompt, slot)) + 1
    _book(routes).expire()
    clock.now += 10_000                      # past any lapse grace
    _book(routes).expire()
    assert {h: contracts._debt.get(h, 0.0) for h in ("5A", "5B")} == {"5A": 0.0, "5B": 0.0}
    assert contracts._debt == debt_before or set(contracts._debt) <= {"5C"}
    assert not any(contracts._lapses.get(c.contract_id) for c in contracts._contracts if c.hotkey in ("5A", "5B"))
    # Leased again as any open slot.
    again = _lease(client, "5D")
    assert again["leased"] is True and (again["prompt_index"], again["slot"]) == (prompt, slot)


def test_twins_not_handed_out_within_a_lease_time_free_the_slot(fake_r2, monkeypatch):
    client, routes, _, _, clock = _tail_order(fake_r2, monkeypatch)
    _fill_two(client, routes, clock)
    prompt, slot = _lapse(client, routes, clock)
    assert _lease(client, "5D")["reason"] == "no_free_slot"
    clock.now += _book(routes).seconds + 1
    again = _lease(client, "5D")
    assert again["leased"] is True and (again["prompt_index"], again["slot"]) == (prompt, slot)
    assert not _book(routes).held("5D", prompt, slot).twin


def test_first_valid_answer_delivered_second_paid_not_delivered(fake_r2, monkeypatch):
    client, routes, contracts, records, clock = _tail_order(fake_r2, monkeypatch)
    _fill_two(client, routes, clock)
    prompt, slot = _lapse(client, routes, clock)
    _twin_leases(client, prompt, slot)
    observed = []
    monkeypatch.setattr(contracts, "observe_delivery", lambda hotkey, *a, **k: observed.append(hotkey))
    monkeypatch.setattr(contracts, "observe_tokens", lambda tokens: observed.append(tokens))
    first = _submit_as(client, "5B", prompt, slot)
    assert first["accepted"] is True and "tail_twin" not in first["detail"]
    second = _submit_as(client, "5A", prompt, slot)
    assert second["accepted"] is True and second["detail"]["tail_twin"] is True
    by_hotkey = {record["hotkey"]: record for record in records.submissions.values()
                 if (record["prompt_index"], record["cursor"]) == (prompt, slot)}
    assert "tail_twin" not in by_hotkey["5B"] and by_hotkey["5A"]["tail_twin"] is True
    # Paid at its own lease's price; not a delivery of the order (its holder's rate is unchanged).
    assert contracts.params.alpha_of(by_hotkey["5A"]["lease_price"]) == pytest.approx(0.3)
    assert observed == [17, "5B"]
    # Its twin lease ended uncharged; the lapsed holder's lease is charged once someone else took the slot.
    assert contracts._debt.get("5A", 0.0) == 0.0 and contracts._debt.get("5B", 0.0) == 0.0
    assert contracts._debt.get("5C", 0.0) > 0
    # One pay per twin lease.
    assert _book(routes).twin_open("5A", prompt, slot) is None


def test_second_twin_after_its_lease_expired_is_not_paid(fake_r2, monkeypatch):
    client, routes, contracts, records, clock = _tail_order(fake_r2, monkeypatch)
    _fill_two(client, routes, clock)
    prompt, slot = _lapse(client, routes, clock)
    _twin_leases(client, prompt, slot)
    assert _submit_as(client, "5B", prompt, slot)["accepted"] is True
    open_twin = _book(routes).twin_open("5A", prompt, slot)
    assert open_twin is not None
    clock.now = open_twin.expires_at + 1
    late = _submit_as(client, "5A", prompt, slot)
    assert late["accepted"] is False
    assert not any(record.get("tail_twin") for record in records.submissions.values())
    assert contracts._debt.get("5A", 0.0) == 0.0


def test_twins_decided_in_one_turn_still_pay_the_second(fake_r2, monkeypatch):
    """Both twins answer before either settles: the ledger takes the first and refuses the second as taken; the
    second is still a twin on time, so it is paid as one."""
    client, routes, contracts, records, clock = _tail_order(fake_r2, monkeypatch)
    _fill_two(client, routes, clock)
    prompt, slot = _lapse(client, routes, clock)
    _twin_leases(client, prompt, slot)
    book = _book(routes)
    settle = book.settle
    monkeypatch.setattr(book, "settle", lambda *args: None)      # the first twin's settle comes later
    assert _submit_as(client, "5B", prompt, slot)["accepted"] is True
    monkeypatch.setattr(book, "settle", settle)
    second = _submit_as(client, "5A", prompt, slot)
    assert second["accepted"] is True and second["detail"]["tail_twin"] is True, second
    book.settle(prompt, slot, "5B")
    assert book.twin_open("5B", prompt, slot) is None and book.twin_open("5A", prompt, slot) is None
    assert sum(1 for record in records.submissions.values() if record.get("tail_twin")) == 1


def test_lapse_before_tail_not_duplicated(fake_r2, monkeypatch):
    client, routes, _, _, clock = _tail_order(fake_r2, monkeypatch, tail_share=order_contracts.TAIL_SHARE)
    prompt, slot = _lapse(client, routes, clock)
    assert _book(routes)._queued == {}
    assert _lease(client, "5A")["leased"] is True


def test_without_two_reliable_miners_the_slot_is_leased_again(fake_r2, monkeypatch):
    client, routes, _, _, clock = _tail_order(fake_r2, monkeypatch, asks=(("5A", 0.3), ("5C", 0.1)))
    _fill_two(client, routes, clock)
    prompt, slot = _lapse(client, routes, clock)
    # Only 5A besides the lapsed holder: no twins, the slot opens as any other.
    assert _book(routes)._queued == {}
    again = _lease(client, "5A")
    assert (again["prompt_index"], again["slot"]) == (prompt, slot) and not _book(routes).held("5A", prompt, slot).twin


def test_tail_pair_two_fastest_reliable():
    contracts, clock, standing, _ = make_contracts(slots=12)
    for hotkey, alpha in (("5A", 0.3), ("5B", 0.2), ("5C", 0.1), ("5D", 0.15)):
        contracts.post_ask(hotkey, alpha, 3)
    close_window(contracts, clock)
    assert not contracts.in_tail()
    contracts.note_progress(98, 100)
    assert contracts.in_tail()
    by_hotkey = {c.hotkey: c for c in contracts._contracts}
    for hotkey, rate in (("5A", 1.0), ("5B", 5.0), ("5C", 3.0), ("5D", 9.0)):
        contract = by_hotkey[hotkey]
        contract.deliveries, contract.lease_seconds, contract.delivered_tokens = 8, 100.0, 100.0 * rate
    # 5D is the fastest but unreliable.
    standing.committed(by_hotkey["5D"].operator, 50_000_000)
    assert standing.reliability(by_hotkey["5D"].operator) < order_contracts.TAIL_RELIABILITY
    assert contracts.tail_pair() == ("5B", "5C")
    assert contracts.tail_pair(exclude=("5B",)) == ("5C", "5A")
    assert contracts.tail_pair(exclude=("5B", "5C")) is None


# ------------------------------------------------------------------ the lease book


def _book_on(tmp_path=None):
    job = SimpleNamespace(prompt_start=10, prompt_count=2, prompt_end=12, slots_per_prompt=1,
                          sampling=SimpleNamespace(max_new_tokens=1000, n=1), episode=None)
    ledger = SlotLedger(prompt_start=10, prompt_count=2, slots_per_prompt=1)
    clock = Clock(1000.0)
    charged = []
    state = None if tmp_path is None else tmp_path / "leases.json"
    leases = DrawLeases(job, clock=clock, rng=random.Random(0), seconds=100.0, limit_per_hotkey=False,
                        on_unused=lambda lease, held: charged.append((lease.hotkey, held)), state_path=state)
    return leases, free_draw_slots(job, ledger, lambda p, s: False), clock, charged


def test_an_open_twin_ends_uncharged_released_or_expired(tmp_path):
    leases, _, clock, charged = _book_on(tmp_path)
    a = leases.grant_twin("a", 10, 0, price=1.0, seconds=50, offer=1.0, q=None)
    b = leases.grant_twin("b", 10, 0, price=2.0, seconds=50, offer=2.0, q=None)
    assert leases.refusal("a", 10, 0) is None and leases.refusal("b", 10, 0) is None
    leases.settle(10, 0, "a")
    assert leases.twin_open("a", 10, 0) is None
    assert leases.twin_open("b", 10, 0).lease_id == b.lease_id
    saved = json.loads((tmp_path / "leases.json").read_text())
    assert [row["lease_id"] for row in saved["twins"]] == [b.lease_id] and saved["twins"][0]["twin"] is True
    # Restored after a restart.
    again = DrawLeases(leases._job, clock=clock, seconds=100.0, state_path=tmp_path / "leases.json")
    assert again.twin_open("b", 10, 0) is not None
    clock.now = b.expires_at + 1
    assert leases.twin_open("b", 10, 0) is None and charged == []
    c = leases.grant_twin("c", 11, 0, price=1.0, seconds=50, offer=1.0, q=None)
    leases.grant_twin("d", 11, 0, price=1.0, seconds=50, offer=1.0, q=None)
    leases.settle(11, 0, "d")
    assert leases.release("c", c.lease_id) and charged == [] and a.twin


def test_queued_twins_keep_their_slot_survive_a_restart_and_start_their_clock_when_taken(tmp_path):
    leases, free, clock, charged = _book_on(tmp_path)
    terms = {"price": 1.0, "seconds": 50.0, "offer": 1.0, "q": None}
    leases.queue_twins(10, 0, {"a": terms, "b": terms})
    other = leases.grant("c", free)
    assert (other.prompt_index, other.slot) == (11, 0)            # the queued slot is kept for its twins
    again = DrawLeases(leases._job, clock=clock, seconds=100.0, state_path=tmp_path / "leases.json")
    assert set(again._queued["10:0"]["terms"]) == {"a", "b"}
    clock.now += 40
    (twin,) = leases.take_twins("a")
    assert twin.twin and twin.granted_at == clock.now and twin.expires_at == clock.now + 50
    assert leases.take_twins("a") == [] and leases.counts() == {"c": 1}
    clock.now = twin.expires_at + 1
    leases.expire()
    assert charged == [] and leases.holders(10, 0) == []
    clock.now += 100                                               # the queue's lease time ran out: open again
    assert leases.take_twins("b") == [] and leases._queued == {}


def test_an_auction_lease_file_has_no_twin_fields(tmp_path):
    leases, free, _, _ = _book_on(tmp_path)
    leases.grant("a", free, price=1.0)
    saved = json.loads((tmp_path / "leases.json").read_text())
    assert "twins" not in saved and all("twin" not in row for row in saved["leases"])


# ------------------------------------------------------------------ delivery and the bill


def test_customer_billed_once(tmp_path):
    """Delivery (and its billing basis) and the job's status leave the twin out; its miner is still paid."""
    from reliquary.validator.corpus_job_status import JobStats, job_status
    from tests.unit.test_delivery_v3 import SET_ROWS, _export, _job, _Records as _V3Records, _sid

    plain, _ = _export(tmp_path / "plain", _job(), _V3Records(), set_rows=SET_ROWS)
    records = _V3Records()
    twin = _sid(99)
    records.verdicts[twin] = {"passed": True, "audited": True, "tail_twin": True, "token_count": 3}
    records.subs[twin] = {"hotkey": "HKT", "prompt_index": 0, "cursor": 0, "tail_twin": True,
                          "rendered_prompt": records.subs[_sid(0)]["rendered_prompt"],
                          "completions": [{"text": "twin", "tokens": [4, 4, 99]}]}
    with_twin, root = _export(tmp_path / "twin", _job(), records, set_rows=SET_ROWS)
    report = json.loads((root / "report.json").read_text())
    assert with_twin["billing"] == plain["billing"] and with_twin["rows"] == plain["rows"]
    assert report["counts"]["tail_twin"] == 1

    class _SlotsView:
        filled = 2

        def snapshot(self):
            return {0: 1, 1: 1}

        def remaining(self, index):
            return 0

    stats = JobStats()
    stats.observe("plain", {"passed": True, "token_count": 10})
    stats.observe("twin", {"passed": True, "token_count": 10, "tail_twin": True})
    job = SimpleNamespace(prompt_count=2, prompt_source="math")
    status = job_status(job_id="j", job=job, slots=_SlotsView(), stats=stats, settled=0,
                        totals={"verdicts": 1, "passed": 1, "verified_tokens": 10}, retired=False)
    assert (status["audited"], status["passed"], status["verified_tokens"]) == (2, 2, 20)


def test_record_store_keeps_tail_twin_on_priced_records_only():
    from reliquary.infrastructure import corpus_record_store as store
    from reliquary.infrastructure.corpus_record_store import _record_identity, submission_meta
    from reliquary.protocol.corpus_submission import CorpusCompletion
    from tests.unit.test_corpus_service import EOS

    completion = CorpusCompletion(tokens=[7, 7, EOS], text="x").model_dump()
    record = {"schema": store.RECORD_SCHEMA_V1, "submission_id": "ab" * 32, "job_id": "swe-v1", "hotkey": "5A",
              "cursor": 0, "prompt_index": 0, "rendered_prompt": "p", "received_at": 1.0, "token_count": 3,
              "completions": [completion]}
    priced = {**record, "lease_price": 1e-6, "lease_debit": 0.0}
    _record_identity("swe-v1", "ab" * 32, {**priced, "tail_twin": True})
    for bad in ({**priced, "tail_twin": False}, {**priced, "tail_twin": 1}, {**record, "tail_twin": True}):
        with pytest.raises(ValueError):
            _record_identity("swe-v1", "ab" * 32, bad)
    tail = json.dumps({"cursor": 0, "hotkey": "5A", "received_at": 2.0, "token_count": 9, "lease_price": 1.5e-6,
                       "lease_debit": 0.0, "tail_twin": True, "completions": []}, sort_keys=True)
    assert submission_meta(tail.replace(" ", "").encode())["tail_twin"] is True
    assert "tail_twin" not in submission_meta(json.dumps(
        {"cursor": 0, "hotkey": "5A", "received_at": 2.0, "token_count": 9}).replace(" ", "").encode())


def test_the_verdict_carries_tail_twin_and_the_settlement_pays_it_outside_the_counts():
    from reliquary.validator.corpus_auditor import CorpusAuditor
    from reliquary.validator.corpus_period_settlement import CorpusPeriodSettler
    from tests.unit.test_corpus_period_settlement import GENESIS, Archives, Records, at, verdict

    auditor = CorpusAuditor.__new__(CorpusAuditor)
    auditor._meta, auditor._lease_terms, auditor._arrivals = {}, {}, {}
    auditor._judged, auditor._unjudged, auditor._clock = set(), {}, lambda: 5.0
    auditor._remember("s1", {"hotkey": "h", "received_at": 1.0, "token_count": 3, "lease_price": 1e-6,
                             "lease_debit": 0.0, "tail_twin": True})
    assert auditor._verdict("s1", "h", 3, {"passed": True}, None)["tail_twin"] is True

    records, archives = Records(), Archives()
    records.verdicts = {
        "a1": {**verdict("a1", "a", 1000, at(3)), "lease_price": 2e-5, "lease_debit": 0.0},
        "b1": {**verdict("b1", "b", 1000, at(3)), "lease_price": 3e-5, "lease_debit": 0.0, "tail_twin": True},
    }
    settler = CorpusPeriodSettler(task_id="t", job_id="t", cap=0.5, records=records, archives=archives,
                                  oldest_pending=lambda: None, genesis=lambda: GENESIS,
                                  clock=lambda: at(5, 1000), max_price=1e-4)
    asyncio.run(settler.settle_once())
    (doc,) = archives.docs.values()
    # The twin's miner is paid its own price, inside the period's budget (its tokens count there)...
    assert doc["rewards_by_hotkey"] == {"a": pytest.approx(0.02), "b": pytest.approx(0.03)}
    assert records.state["period_tokens"]["3"] == 2000
    # ...but never in the job's public counts.
    totals = records.state["totals"]
    assert (totals["verdicts"], totals["passed"], totals["verified_tokens"]) == (1, 1, 1000)


def test_a_failed_twin_reopens_no_slot():
    from reliquary.validator.corpus_auditor import CorpusAuditor

    class _Recs:
        async def read_submission(self, job_id, sid):
            return {"prompt_index": 0, "cursor": 0, "hotkey": "h", "tail_twin": sid == "twin"}

    auditor = CorpusAuditor.__new__(CorpusAuditor)
    auditor._records, auditor._job_id = _Recs(), "j"
    entries = asyncio.run(auditor._failure_entries(["twin", "plain"], draw=True))
    assert entries == [(0, "plain", 0, "h")]
