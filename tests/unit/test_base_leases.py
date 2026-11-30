"""A base job's leases drop for free: no lapse, no unused entry, no ``on_unused`` call."""
from __future__ import annotations

import random
from pathlib import Path

from reliquary.corpus.draw_leases import MAX_LEASES_PER_HOTKEY, DrawLeases, free_draw_slots
from reliquary.corpus.slots import SlotLedger
from tests.unit.contract_helpers import make_base_order
from tests.unit.test_corpus_service import _r2_client, fake_r2  # noqa: F401  (fixtures)
from tests.unit.test_draw_leases import Clock, _job
from tests.unit.test_token_auction_routes import _lease, _Records, _route


def _book(*, free_drops, prompts=400, slots=2, state_path=None, clock=None, calls=None):
    job = _job(prompts, slots)
    ledger = SlotLedger(prompt_start=10, prompt_count=prompts, slots_per_prompt=slots)
    taken: set = set()
    clock = clock or Clock()
    calls = calls if calls is not None else []
    book = DrawLeases(job, clock=clock, rng=random.Random(0), seconds=100.0, free_drops=free_drops,
                      on_unused=lambda lease, held: calls.append((lease.lease_id, held)), state_path=state_path)
    return book, clock, calls, free_draw_slots(job, ledger, lambda p, s: (p, s) in taken), taken


def test_base_lease_expiry_is_free():
    book, clock, calls, free, _ = _book(free_drops=True)
    lease = book.grant("hk", free)
    clock.now += book.seconds + 1
    book.expire()
    assert calls == [] and not book._unused and not book._lapsed
    assert book.held("hk", lease.prompt_index, lease.slot) is None
    assert book.cap("hk") == MAX_LEASES_PER_HOTKEY
    # A lapse would have charged it one lease time later: still nothing.
    clock.now += book.seconds + 1
    book.expire()
    assert calls == [] and book.cap("hk") == MAX_LEASES_PER_HOTKEY


def test_base_lease_release_is_free_and_slot_reopens():
    book, clock, calls, free, _ = _book(free_drops=True, prompts=1, slots=1)
    lease = book.grant("hk", free)
    clock.now += 10
    assert book.release("hk", lease.lease_id)
    assert calls == [] and not book._unused and len(book) == 0
    again = book.grant("other", free)
    assert (again.prompt_index, again.slot) == (lease.prompt_index, lease.slot)


def test_late_base_delivery_after_slot_released_to_another_follows_slot_rules():
    book, clock, calls, free, taken = _book(free_drops=True, prompts=1, slots=1)
    first = book.grant("a", free)
    clock.now += book.seconds + 1
    second = book.grant("b", free)
    assert (second.prompt_index, second.slot) == (first.prompt_index, first.slot)
    # The first holder's lease is gone: its late delivery is refused while "b" holds the slot.
    assert book.refusal("a", first.prompt_index, first.slot) == "draw_slot_leased"
    book.settle(second.prompt_index, second.slot, "b")
    assert calls == [] and not book._unused


def test_auction_book_unchanged_when_free_drops_false():
    book, clock, calls, free, _ = _book(free_drops=False)
    expired = book.grant("hk", free)
    released = book.grant("hk", free)
    clock.now += 40
    assert book.release("hk", released.lease_id)
    assert calls == [(released.lease_id, 0.4)]
    clock.now += book.seconds
    book.expire()
    assert expired.lease_id in book._lapsed and len(calls) == 1
    clock.now += book.seconds + 1
    book.expire()
    assert calls[-1] == (expired.lease_id, 1.0) and len(book._unused["hk"]) == 1
    assert book.cap("hk") == MAX_LEASES_PER_HOTKEY >> 1


def test_restart_restores_base_leases_uncharged(tmp_path):
    path = tmp_path / "base.leases.json"
    book, clock, calls, free, _ = _book(free_drops=True, state_path=path)
    leases = [book.grant("hk", free) for _ in range(3)]
    restored, _, calls, _, _ = _book(free_drops=True, state_path=path, clock=clock, calls=calls)
    assert {lease.lease_id for lease in restored.held_by("hk")} == {lease.lease_id for lease in leases}
    clock.now += restored.seconds + 1
    restored.expire()
    assert calls == [] and not restored._unused and not restored._lapsed and len(restored) == 0
    again, _, calls, _, _ = _book(free_drops=True, state_path=path, clock=clock, calls=calls)
    assert len(again) == 0 and not again._unused and not again._lapsed and calls == []


def test_base_order_job_gets_a_free_drop_book(fake_r2, tmp_path):
    order, _, _, _ = make_base_order(state_path=Path(tmp_path) / "base.json")
    client, router = _route(fake_r2, order, _Records(), prompts=8)
    answer = _lease(client, "5A")
    assert answer["leased"] is True, answer
    book = router.draw_leases["swe-v1"]
    assert book._free_drops and book._limit and book._on_unused is None and book._on_lapse is None
    assert book._state_path == Path(tmp_path) / "base.leases.json"
    assert order._holdings() == {"5A": 1}


def test_a_complete_base_job_says_ended_in_its_view(fake_r2, tmp_path, monkeypatch):
    order, _, _, _ = make_base_order()
    client, _ = _route(fake_r2, order, _Records(), prompts=8)
    assert _lease(client, "5A")["leased"] is True and order.view()["ended"] is False
    monkeypatch.setattr(SlotLedger, "filled", property(lambda self: self.total))
    monkeypatch.setattr(SlotLedger, "is_complete", property(lambda self: True))
    assert _lease(client, "5B")["reason"] == "job_complete"
    assert order.view()["ended"] is True                       # followers stop starting it
