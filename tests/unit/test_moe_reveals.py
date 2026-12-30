import pytest

from reliquary.moe.reveals import RevealBook
from reliquary.moe.routing import RoutingShape, encode_routing, routing_sha256
from reliquary.tinker_market.store import Commitment

SHAPE = RoutingShape(layers=2, top_k=2, experts=8)
BASE = "qwen4-35b-a3b"


def _canonical(rows: int) -> bytes:
    return bytes([0, 1, 2, 3] * rows)          # rows x 2 layers x top-2, sorted, no duplicates


def _commitment(canonical: bytes, *, miner="5Miner", prompt_len=2, completion_len=2) -> Commitment:
    return Commitment(miner, routing_sha256(canonical), prompt_len, completion_len, 0.0)


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def _book(tmp_path, clock=None, outcomes=None):
    outcomes = [] if outcomes is None else outcomes
    book = RevealBook(tmp_path / "routing.sqlite3", base=BASE, shape=SHAPE, deadline_s=600.0,
                      now=clock or Clock(), on_outcome=lambda *a: outcomes.append(a))
    return book, outcomes


def test_a_matching_reveal_is_stored_for_the_auditor(tmp_path):
    book, outcomes = _book(tmp_path)
    canon = _canonical(3)                      # 2 prompt + 2 completion - 1 rows
    book.request("j1", 0, _commitment(canon))
    assert book.open_for("5Miner") == [("j1", 0)]
    assert book.state("j1", 0) == "pending" and book.routing("j1", 0) is None
    assert book.reveal("5Miner", "j1", 0, encode_routing(canon)) == "revealed"
    assert book.routing("j1", 0) == canon and book.state("j1", 0) == "revealed"
    assert book.open_for("5Miner") == []
    assert outcomes == [("5Miner", "revealed", "j1/0")]


def test_a_hash_mismatch_is_invalid(tmp_path):
    book, outcomes = _book(tmp_path)
    book.request("j1", 0, _commitment(_canonical(3)))
    other = bytes([0, 1, 2, 4] * 3)
    assert book.reveal("5Miner", "j1", 0, encode_routing(other)) == "invalid"
    assert outcomes == [("5Miner", "invalid", "j1/0")]
    assert book.state("j1", 0) == "failed" and book.routing("j1", 0) is None


def test_a_wrong_row_count_is_invalid(tmp_path):
    book, outcomes = _book(tmp_path)
    short = _canonical(2)
    book.request("j1", 0, _commitment(short))  # the hash matches, the row count does not
    assert book.reveal("5Miner", "j1", 0, encode_routing(short)) == "invalid"
    assert outcomes == [("5Miner", "invalid", "j1/0")]


def test_a_late_reveal_is_missed(tmp_path):
    clock = Clock()
    book, outcomes = _book(tmp_path, clock)
    canon = _canonical(3)
    book.request("j1", 0, _commitment(canon))
    clock.t += 599
    book.sweep()
    assert book.state("j1", 0) == "pending"
    clock.t += 2
    book.sweep()
    assert book.state("j1", 0) == "missed" and outcomes == [("5Miner", "missed", "j1/0")]
    assert book.open_for("5Miner") == []
    assert book.reveal("5Miner", "j1", 0, encode_routing(canon)) == "missed"
    assert book.state("j1", 0) == "missed" and book.routing("j1", 0) is None
    assert outcomes == [("5Miner", "missed", "j1/0")]


def test_a_reveal_past_the_deadline_before_the_sweep_is_missed(tmp_path):
    clock = Clock()
    book, outcomes = _book(tmp_path, clock)
    canon = _canonical(3)
    book.request("j1", 0, _commitment(canon))
    clock.t += 601
    assert book.open_for("5Miner") == []
    assert book.reveal("5Miner", "j1", 0, encode_routing(canon)) == "missed"
    book.sweep()
    assert outcomes == [("5Miner", "missed", "j1/0")]


def test_only_the_committing_miner_may_reveal(tmp_path):
    book, outcomes = _book(tmp_path)
    canon = _canonical(3)
    book.request("j1", 0, _commitment(canon))
    with pytest.raises(PermissionError):
        book.reveal("5Other", "j1", 0, encode_routing(canon))
    assert book.open_for("5Other") == [] and book.state("j1", 0) == "pending" and outcomes == []
    with pytest.raises(KeyError):
        book.reveal("5Miner", "j9", 0, encode_routing(canon))


def test_a_request_is_idempotent(tmp_path):
    clock = Clock()
    book, outcomes = _book(tmp_path, clock)
    canon = _canonical(3)
    book.request("j1", 0, _commitment(canon))
    clock.t += 400
    book.request("j1", 0, _commitment(canon))  # does not restart the deadline
    assert book.open_for("5Miner") == [("j1", 0)]
    clock.t += 201
    book.sweep()
    assert book.state("j1", 0) == "missed"
    book.request("j1", 0, _commitment(canon))  # nor reopen a closed request
    assert book.state("j1", 0) == "missed" and outcomes == [("5Miner", "missed", "j1/0")]


def test_the_book_survives_a_restart(tmp_path):
    clock = Clock()
    book, _ = _book(tmp_path, clock)
    canon = _canonical(3)
    book.request("j1", 0, _commitment(canon))
    book.request("j1", 1, _commitment(canon))
    assert book.reveal("5Miner", "j1", 0, encode_routing(canon)) == "revealed"
    book.close()
    again, outcomes = _book(tmp_path, clock)
    assert again.routing("j1", 0) == canon
    assert again.open_for("5Miner") == [("j1", 1)]
    assert again.reveal("5Miner", "j1", 1, encode_routing(canon)) == "revealed"
    assert outcomes == [("5Miner", "revealed", "j1/1")]


def test_rows_of_another_base_are_not_seen(tmp_path):
    book, _ = _book(tmp_path)
    canon = _canonical(3)
    book.request("j1", 0, _commitment(canon))
    book.close()
    other = RevealBook(tmp_path / "routing.sqlite3", base="other-base", shape=SHAPE, deadline_s=600.0,
                       now=Clock(), on_outcome=lambda *a: None)
    assert other.open_for("5Miner") == [] and other.state("j1", 0) is None


def test_extend_shifts_the_pending_requests_only(tmp_path):
    clock = Clock()
    book, outcomes = _book(tmp_path, clock)
    canon = _canonical(3)
    book.request("j1", 0, _commitment(canon))
    book.request("j2", 0, _commitment(canon))
    assert book.reveal("5Miner", "j2", 0, encode_routing(canon)) == "revealed"
    clock.t += 1000                            # the market was down 1000 s
    book.extend(1000.0)
    book.sweep()
    assert book.state("j1", 0) == "pending" and book.open_for("5Miner") == [("j1", 0)]
    assert book.reveal("5Miner", "j1", 0, encode_routing(canon)) == "revealed"
    assert book.state("j2", 0) == "revealed"
    book.extend(0.0)                           # no gap: nothing to do


def test_expired_rows_are_dropped_a_batch_at_a_time_the_oldest_first(tmp_path):
    clock = Clock()
    book, _ = _book(tmp_path, clock)
    canon = _canonical(3)
    for k in range(5):
        book.request(f"j{k}", 0, _commitment(canon))
        assert book.reveal("5Miner", f"j{k}", 0, encode_routing(canon)) == "revealed"
        clock.t += 1
    book.request("open", 0, _commitment(canon))
    assert book.prune() == 0
    clock.t = 1000.0 + book.retention_s + 3.5          # the first four are past their retention
    book.sweep()
    assert book.state("j0", 0) == "revealed", "a sweep drops nothing"
    assert book.prune(3) == 3 and book.state("j2", 0) is None and book.state("j3", 0) == "revealed"
    assert book.prune(3) == 1 and book.prune(3) == 0
    assert book.routing("j4", 0) == canon and book.state("open", 0) == "missed"


def test_what_a_front_closed_is_counted_once_by_the_core(tmp_path):
    core, outcomes = _book(tmp_path)
    front = RevealBook(tmp_path / "routing.sqlite3", base=BASE, shape=SHAPE, deadline_s=600.0, now=Clock(),
                       on_outcome=None)
    canon = _canonical(3)
    for job in ("j1", "j2"):
        core.request(job, 0, _commitment(canon))
    assert front.open_for("5Miner") == [("j1", 0), ("j2", 0)]
    assert front.reveal("5Miner", "j2", 0, encode_routing(canon)) == "revealed"
    assert front.reveal("5Miner", "j1", 0, encode_routing(bytes([0, 1, 2, 4] * 3))) == "invalid"
    assert front.reveal("5Miner", "j2", 0, encode_routing(canon)) == "revealed", "asked again: the same answer"
    assert core.routing("j2", 0) == canon and outcomes == []
    assert front.report() == 0
    core.sweep()
    core.sweep()
    assert outcomes == [("5Miner", "revealed", "j2/0"), ("5Miner", "invalid", "j1/0")], "in the order they closed"


def test_an_outcome_whose_count_fails_is_not_counted_twice(tmp_path):
    seen = []

    def on_outcome(*a):
        seen.append(a)
        raise OSError("disk")

    core = RevealBook(tmp_path / "routing.sqlite3", base=BASE, shape=SHAPE, deadline_s=600.0, now=Clock(),
                      on_outcome=on_outcome)
    front = RevealBook(tmp_path / "routing.sqlite3", base=BASE, shape=SHAPE, deadline_s=600.0, now=Clock(),
                       on_outcome=None)
    core.request("j1", 0, _commitment(_canonical(3)))
    front.reveal("5Miner", "j1", 0, "junk")
    with pytest.raises(OSError):
        core.report()
    assert core.report() == 0 and len(seen) == 1


def test_the_book_answers_while_an_expired_routing_is_dropped(tmp_path):
    import threading

    clock = Clock()
    book, _ = _book(tmp_path, clock)
    canon = _canonical(3)
    for job in ("old", "new"):
        book.request(job, 0, _commitment(canon))
    book.reveal("5Miner", "old", 0, encode_routing(canon))
    clock.t += book.retention_s + 1
    entered, gate = threading.Event(), threading.Event()
    book._prune_db = book._open()
    book._prune_db.set_trace_callback(lambda q: (entered.set(), gate.wait(10)))
    dropping = threading.Thread(target=book.prune)
    dropping.start()
    assert entered.wait(10)
    assert book.state("old", 0) == "revealed" and book.routing("old", 0) == canon
    gate.set()
    dropping.join(10)
    assert book.state("old", 0) is None and book.state("new", 0) == "pending"
    book.close()
    assert book.prune() == 0, "closed meanwhile"


def test_named_closed_rows_are_dropped_and_no_open_one(tmp_path):
    clock = Clock()
    book, _ = _book(tmp_path, clock)
    canon = _canonical(3)
    for job in ("a", "b", "open"):
        book.request(job, 0, _commitment(canon))
    book.reveal("5Miner", "a", 0, encode_routing(canon))
    clock.t += 5
    book.reveal("5Miner", "b", 0, encode_routing(canon))
    assert [(j, i) for _, j, i in book.closed_before(clock.t)] == [("a", 0)]
    rows = book.closed_before(clock.t + 1)
    assert [j for _, j, _ in rows] == ["a", "b"]
    every = [r for r, in book.db.execute("SELECT rowid FROM reveals")]
    assert book.drop([rows[0][0]]) == 1 and book.state("a", 0) is None and book.routing("b", 0) == canon
    assert book.drop(every) == 1 and book.state("open", 0) == "pending" and book.drop([]) == 0
