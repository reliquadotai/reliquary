"""A base prompt no miner can serve (2026-12-08: WildChat prompts of 100-750 KB, past every miner's context) was
leased and handed back within a second, by miner after miner, for hours: its shard never filled, so the base plan
never opened the next one and the miners sat idle. A slot handed back quickly by ``UNSERVABLE_RELEASES`` distinct
hotkeys is unservable: no longer leased, and exhausted in the ledger so the order completes."""
from __future__ import annotations

import asyncio
import random
from pathlib import Path

from reliquary.corpus.draw_leases import QUICK_RELEASE_SECONDS, UNSERVABLE_RELEASES, DrawLeases, free_draw_slots
from reliquary.corpus.slots import SlotLedger
from tests.unit.contract_helpers import make_base_order
from tests.unit.test_corpus_service import _r2_client, fake_r2  # noqa: F401  (fixtures)
from tests.unit.test_draw_leases import Clock, _job
from tests.unit.test_token_auction_routes import _lease, _Records, _route


def _book(*, free_drops=True, prompts=1, slots=1):
    job = _job(prompts, slots)
    ledger = SlotLedger(prompt_start=10, prompt_count=prompts, slots_per_prompt=slots)
    clock = Clock()
    book = DrawLeases(job, clock=clock, rng=random.Random(0), seconds=100.0, free_drops=free_drops,
                      on_unused=lambda lease, held: None)
    return book, clock, ledger, free_draw_slots(job, ledger, lambda p, s: book.unservable(p, s))


def _hand_back(book, clock, free, hotkey, after=1.0):
    lease = book.grant(hotkey, free)
    assert lease is not None
    clock.now += after
    assert book.release(hotkey, lease.lease_id)
    return lease.prompt_index, lease.slot


def test_a_slot_handed_back_quickly_by_enough_hotkeys_is_unservable():
    book, clock, _, free = _book()
    for i in range(UNSERVABLE_RELEASES - 1):
        key = _hand_back(book, clock, free, f"h{i}")
        assert not book.unservable(*key)
    key = _hand_back(book, clock, free, "last")
    assert book.unservable(*key)
    assert book.grant("another", free) is None                 # no longer leased
    assert book.take_unservable() == [key] and book.take_unservable() == []


def test_one_hotkey_handing_back_again_and_again_counts_once():
    book, clock, _, free = _book()
    for _ in range(3 * UNSERVABLE_RELEASES):
        key = _hand_back(book, clock, free, "same")
    assert not book.unservable(*key)


def test_a_slow_hand_back_is_a_miner_stopping_not_an_unservable_prompt():
    book, clock, _, free = _book()
    for i in range(2 * UNSERVABLE_RELEASES):
        key = _hand_back(book, clock, free, f"h{i}", after=QUICK_RELEASE_SECONDS + 1)
    assert not book.unservable(*key)


def test_only_base_books_judge_hand_backs():
    book, clock, _, free = _book(free_drops=False)
    for i in range(2 * UNSERVABLE_RELEASES):
        key = _hand_back(book, clock, free, f"h{i}")
    assert not book.unservable(*key) and book.take_unservable() == []


def test_an_exhausted_slot_completes_its_prompt():
    ledger = SlotLedger(prompt_start=10, prompt_count=2, slots_per_prompt=1)
    assert ledger.prompt_state(10) == "open"
    assert ledger.exhaust_slot(10, 0) is True
    assert ledger.slot_exhausted(10, 0) and ledger.prompt_state(10) == "exhausted"
    assert ledger.exhaust_slot(10, 0) is False                 # already
    assert ledger.prompt_counts() == {"complete": 0, "exhausted": 1, "open": 1}


def test_a_base_job_exhausts_a_prompt_every_miner_hands_back(fake_r2, tmp_path):
    import collections

    order, _, _, _ = make_base_order(state_path=Path(tmp_path) / "base.json")
    client, router = _route(fake_r2, order, _Records(), prompts=4)
    handed = collections.defaultdict(set)
    unservable = None
    for i in range(40):
        hotkey = f"5H{i}"
        answer = _lease(client, hotkey)
        assert answer["leased"] is True, answer
        key = (answer["prompt_index"], answer["slot"])
        release = {"job_id": "swe-v1", "miner_hotkey": hotkey, "lease_id": answer["lease_id"], "signature": "ok"}
        assert client.post("/corpus/lease/release", json=release).json()["reason"] == "released"
        handed[key].add(hotkey)
        if len(handed[key]) >= UNSERVABLE_RELEASES:
            unservable = key
            break
    assert unservable is not None
    _, state = asyncio.run(router.ledger_state())
    assert state.slots.prompt_state(unservable[0]) == "exhausted"
    # Never leased again: the three other slots are, then nothing is left.
    leased = [_lease(client, f"5X{i}") for i in range(4)]
    assert [a["leased"] for a in leased] == [True, True, True, False]
    assert unservable not in {(a["prompt_index"], a["slot"]) for a in leased[:3]}


def test_an_unservable_slot_leaves_the_jobs_total():
    ledger = SlotLedger(prompt_start=10, prompt_count=2, slots_per_prompt=1)
    ledger.consume(11)
    assert not ledger.is_complete
    ledger.exhaust_slot(10, 0)
    assert ledger.total == 1 and ledger.is_complete
