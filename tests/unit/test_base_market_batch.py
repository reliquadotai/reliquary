"""What an operator may hold on a base market: a multiple of the sequences its hotkeys really run at once."""
from __future__ import annotations

import pytest

from reliquary.base_market import batch as batch_module
from reliquary.base_market.batch import (
    FLOOR_SEQUENCES,
    HALF_LIFE_S,
    SPAN_MIN_S,
    WINDOW_S,
    BatchCap,
)
from reliquary.tinker_market.jobs import SampleJob
from tests.unit.test_base_market_deliveries import Fleet
from tests.unit.test_base_market_runtime import Clock


def _run(cap, clock, engines, seconds=WINDOW_S, tokens=3000, wait=None):
    """``engines``: hotkey -> (sequences it runs at once, tokens a second of each); jobs of 4 sequences, spread evenly.
    ``wait``: hotkey -> how long its jobs wait before they run, given the job's rank."""
    start, events = clock.t, []
    for hk, (batch, speed) in engines.items():
        took = tokens / speed
        for slot in range(batch // 4):
            at = took * slot / (batch // 4)
            n = 0
            while (at := at + took) <= seconds:
                events.append((at, hk, took + ((wait or {}).get(hk) or (lambda n: 0.0))(n)))
                n += 1
    for at, hk, held in sorted(events):
        clock.t = start + at
        cap.delivered(hk, clock.t - held, [tokens] * 4)
    clock.t = start + seconds


def test_the_batch_is_what_runs_whatever_waits():
    clock = Clock()
    cap = BatchCap(clock=clock)
    # 5Hoards runs 64 like 5Works; three of its jobs in four waited 20 minutes in its hands
    _run(cap, clock, {"5Works": (64, 45.0), "5Hoards": (64, 45.0)},
         wait={"5Hoards": lambda n: 0.0 if n % 3 == 0 else 1200.0})
    assert cap.batch("5Works") == pytest.approx(64, rel=0.15)
    assert cap.batch("5Hoards") == pytest.approx(64, rel=0.15)
    assert cap.limit("5Works") == pytest.approx(192, rel=0.15)


def test_a_wide_slow_engine_is_measured_as_wide():
    clock = Clock()
    cap = BatchCap(clock=clock)
    _run(cap, clock, {"5Wide": (200, 16.0), "5A": (24, 45.0), "5B": (24, 45.0)})
    assert 120 <= cap.batch("5Wide") <= 220 and cap.limit("5Wide") >= 1.9 * 200


def test_delivering_late_on_purpose_is_bounded_by_the_fleets_speed():
    clock = Clock()
    cap = BatchCap(clock=clock)
    _run(cap, clock, {"5Late": (64, 45.0), "5A": (64, 45.0), "5B": (64, 45.0)}, wait={"5Late": lambda n: 1700.0})
    assert cap.batch("5Late") <= 2 * 64 * 1.1


def test_an_operators_hotkeys_share_one_limit():
    clock = Clock()
    cap = BatchCap(clock=clock, coldkey_of={"5A": "cold", "5B": "cold"}.get)
    _run(cap, clock, {"5A": (64, 45.0), "5B": (64, 45.0)})
    assert cap.limit("5A") == cap.limit("5B") == pytest.approx(3 * 128, rel=0.15)
    assert cap.limit("5Else") == FLOOR_SEQUENCES


def test_a_batch_outlives_a_restart_and_a_lack_of_work():
    clock = Clock()
    cap = BatchCap(clock=clock)
    _run(cap, clock, {"5A": (128, 45.0)})
    batch = cap.batch("5A")
    again = BatchCap(clock=clock)
    again.restore(cap.snapshot())
    assert again.batch("5A") == pytest.approx(batch)
    clock.t += HALF_LIFE_S
    assert again.batch("5A") == pytest.approx(batch / 2)


def _queue(cap, clock, hotkey, *, batch, held, speed, seconds, others=(), outage=None):
    """``hotkey`` runs ``batch`` jobs of 4 at once, in order, and holds ``held``; ``others`` hold only what they run.
    ``outage`` (from, to): nothing is delivered between, all at its end, to the measure ``cap()`` gives then."""
    start, events = clock.t, []
    for hk, run, holds in ((hotkey, batch, held), *((hk, 8, 8) for hk in others)):
        slots, leased = [start] * run, [start] * holds
        n = 0
        while True:
            slots.sort()
            begins = max(slots[0], leased[n])
            tokens = 700 + (n * 7919 % 15600)
            ends = begins + tokens / speed
            if ends > start + seconds:
                break
            slots[0] = ends
            told = outage[1] if outage and outage[0] <= ends - start < outage[1] else ends - start
            leased.append(start + told)
            events.append((start + told, hk, leased[n], tokens))
            n += 1
    for at, hk, at_lease, tokens in sorted(events):
        clock.t = at
        cap(at - start).delivered(hk, at_lease, [tokens] * 4)
    clock.t = start + seconds


def test_a_long_queue_run_in_order_is_bounded_by_the_fleets_speed():
    clock = Clock()
    cap = BatchCap(clock=clock)
    _queue(lambda t: cap, clock, "5Queue", batch=16, held=300, speed=45.0, seconds=7200, others=("5A", "5B", "5C"))
    assert 64 * 0.8 <= cap.batch("5Queue") <= 2 * 64 * 1.4


@pytest.mark.parametrize("held", [40, 120, 250])
@pytest.mark.parametrize("after", [620, 1000, 1800])
def test_a_queue_delivered_after_an_outage_is_not_measured_smaller(held, after):
    """Production, 26 December: a miner that ran over a hundred sequences was measured at 19 after a restart."""
    clock = Clock()
    before, fresh = BatchCap(clock=clock), BatchCap(clock=clock)
    _queue(lambda t: before if t < 3600 else fresh, clock, "5Queue", batch=35, held=held, speed=26.0,
           seconds=3600 + after, others=("5A", "5B", "5C"), outage=(3463, 3600))
    assert fresh.batch("5Queue") >= 140 * 0.75
    assert fresh.limit("5Queue") >= 2 * 140


def test_an_operator_not_measured_yet_has_no_limit_just_after_a_start():
    clock = Clock()
    cap = BatchCap(clock=clock)
    assert cap.limit("5A") == float("inf")
    cap.restore({"5Known": (100.0, clock.t)})
    assert cap.limit("5Known") == pytest.approx(300.0) and cap.limit("5A") == float("inf")
    cap.delivered("5Known", clock.t - 10, [1000])
    clock.t += SPAN_MIN_S
    assert cap.limit("5A") == FLOOR_SEQUENCES


def test_many_hotkeys_do_not_set_the_fleets_speed():
    clock = Clock()
    cap = BatchCap(clock=clock, coldkey_of=lambda hk: "cold" if hk.startswith("5Many") else None)
    many = {f"5Many{n}": (8, 45.0) for n in range(9)}
    _run(cap, clock, {**many, "5A": (64, 45.0), "5B": (64, 45.0)}, wait={hk: lambda n: 1500.0 for hk in many})
    assert cap.batch("5Many0") <= 2 * 8 * 1.2


# ---- on the market ------------------------------------------------------------------------------------------------

def _wide(f, multiple=3.0, floor=6, coldkeys=None):
    f.m.batches.multiple, f.m.batches.floor = multiple, floor
    f.m.batches._since = f.clock.t - SPAN_MIN_S             # not just started
    if coldkeys:
        f.m.batches.coldkey_of = coldkeys.get
    return f


def test_no_job_beyond_the_limit_and_new_ones_as_it_delivers(tmp_path):
    f = _wide(Fleet(tmp_path, window=16))
    held = f.ask("5Works", 16)
    assert len(held) == 6
    assert f.ask("5Works", 16) == [] and f.m.board.refusal == "over_batch"
    f.deliver("5Works", held[:2])
    assert len(f.ask("5Works", 16)) == 2


def test_a_second_hotkey_gives_no_second_limit(tmp_path):
    f = _wide(Fleet(tmp_path, window=16), coldkeys={"5Works": "cold", "5Twin": "cold"})
    f.m.admission.trust.verified("5Twin")
    assert len(f.ask("5Works", 4)) == 4 and len(f.ask("5Twin", 16)) == 2


def test_the_base_task_held_keeps_no_customers_job_from_its_miner(tmp_path):
    f = _wide(Fleet(tmp_path, window=4))
    for n in range(8):
        job = SampleJob(f"b{n}", (1, 2), 1, 4, 1.0, (), None, "ab" * 8)
        f.m.board.submit(job, order="o1", job_class="background")
        if n < 6:
            job.leased_by, job.leased_at, job.lease_expires = "5Works", f.clock.t, f.clock.t + 600
    assert len(f.ask("5Works", 16)) == 4, "the customers' jobs"
    assert f.ask("5Works", 16) == [] and f.m.board.refusal == "over_batch", "no more of the base task"


def test_no_job_is_kept_for_a_miner_at_its_limit(tmp_path):
    f = _wide(Fleet(tmp_path, window=8))
    assert len(f.ask("5Works", 16)) == 6
    f.m.refill_once()
    assert len(f.ask("5New", 8)) == 2


def test_no_limit_at_multiple_zero(tmp_path):
    f = _wide(Fleet(tmp_path, window=16), multiple=0.0)
    assert len(f.ask("5Works", 16)) == 16


def test_an_observed_limit_refuses_nothing_and_says_so(tmp_path, monkeypatch):
    f = _wide(Fleet(tmp_path, window=16))
    f.m.batches.mode = "observe"
    told = []
    monkeypatch.setattr(batch_module.logger, "info", lambda text, *args: told.append(text % args))
    assert len(f.ask("5Works", 16)) == 16
    assert any("observed, not refused" in line for line in told)
    with pytest.raises(ValueError):
        BatchCap(clock=f.clock, mode="off")


def test_the_measure_is_saved_with_the_market(tmp_path):
    f = Fleet(tmp_path)
    f.m.batches._batch["5Works"] = 200.0, f.clock.t
    f.m.save()
    assert f.market().batches.limit("5Works") == pytest.approx(600.0)
