"""Prefix continuation: a gateway turn whose prompt extends a delivered sequence is that sequence's next turn."""
from __future__ import annotations

from reliquary.base_market.continuations import CONTINUATION_TTL_S, Continuations


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def _book(**kw):
    clock = Clock()
    return Continuations(clock=clock, **kw), clock


def test_a_prompt_extending_a_delivered_sequence_matches_it():
    book, _ = _book()
    book.record("o1", [1, 2, 3], [[4, 5]], miner="5A", adapter="aa", turn=0)
    hit = book.match("o1", [1, 2, 3, 4, 5, 9, 9], adapter="aa")
    assert (hit.miner, hit.length, hit.turn) == ("5A", 5, 0)


def test_the_longest_recorded_prefix_wins():
    book, clock = _book()
    book.record("o1", [1, 2], [[3]], miner="5A", adapter=None, turn=0)
    clock.t += 1
    book.record("o1", [1, 2, 3, 7], [[8, 9]], miner="5B", adapter=None, turn=1)
    hit = book.match("o1", [1, 2, 3, 7, 8, 9, 6], adapter=None)
    assert (hit.miner, hit.length, hit.turn) == ("5B", 6, 1)
    assert book.match("o1", [1, 2, 3, 6], adapter=None).miner == "5A"


def test_another_adapter_or_order_does_not_match():
    book, _ = _book()
    book.record("o1", [1, 2], [[3]], miner="5A", adapter="aa", turn=0)
    assert book.match("o1", [1, 2, 3, 4], adapter="bb") is None
    assert book.match("o1", [1, 2, 3, 4], adapter=None) is None
    assert book.match("o2", [1, 2, 3, 4], adapter="aa") is None


def test_an_expired_entry_does_not_match():
    book, clock = _book()
    book.record("o1", [1, 2], [[3]], miner="5A", adapter=None, turn=0)
    clock.t += CONTINUATION_TTL_S - 1
    assert book.match("o1", [1, 2, 3, 4], adapter=None) is not None
    clock.t += 1
    assert book.match("o1", [1, 2, 3, 4], adapter=None) is None


def test_a_shared_shorter_prefix_is_not_a_continuation():
    book, _ = _book()
    book.record("o1", [1, 2, 3], [[4, 5]], miner="5A", adapter=None, turn=0)
    assert book.match("o1", [1, 2, 3, 4, 6, 7], adapter=None) is None      # diverges inside the completion
    assert book.match("o1", [1, 2, 3, 9], adapter=None) is None            # extends only the prompt
    assert book.match("o1", [1, 2, 3, 4, 5], adapter=None) is None         # equal, not a strict prefix
    assert book.match("o1", [1, 2], adapter=None) is None


def test_each_sequence_of_a_job_is_recorded():
    book, _ = _book()
    book.record("o1", [1, 2], [[3, 4], [5], [6, 7, 8]], miner="5A", adapter=None, turn=0)
    assert book.match("o1", [1, 2, 3, 4, 0], adapter=None).length == 4
    assert book.match("o1", [1, 2, 5, 0], adapter=None).length == 3
    assert book.match("o1", [1, 2, 6, 7, 8, 0], adapter=None).length == 5


def test_entries_are_bounded_per_order_oldest_dropped():
    book, clock = _book(max_per_order=2)
    for i in range(3):
        clock.t += 1
        book.record("o1", [1, 2], [[10 + i]], miner=f"5M{i}", adapter=None, turn=0)
    assert book.match("o1", [1, 2, 10, 0], adapter=None) is None
    assert book.match("o1", [1, 2, 11, 0], adapter=None).miner == "5M1"
    assert book.match("o1", [1, 2, 12, 0], adapter=None).miner == "5M2"
    book.record("o2", [1], [[2]], miner="5X", adapter=None, turn=0)          # per order
    assert book.match("o1", [1, 2, 12, 0], adapter=None) is not None


def test_a_rerecorded_sequence_takes_the_newer_miner():
    book, clock = _book()
    book.record("o1", [1, 2], [[3]], miner="5A", adapter=None, turn=0)
    clock.t += 1
    book.record("o1", [1, 2], [[3]], miner="5B", adapter=None, turn=0)
    assert book.match("o1", [1, 2, 3, 4], adapter=None).miner == "5B"


def test_a_hash_hit_with_another_digest_is_refused(monkeypatch):
    book, _ = _book()
    book.record("o1", [1, 2], [[3]], miner="5A", adapter=None, turn=0)
    [entry] = book._orders["o1"].values()
    monkeypatch.setattr(entry, "digest", b"\0" * 32)
    assert book.match("o1", [1, 2, 3, 4], adapter=None) is None
