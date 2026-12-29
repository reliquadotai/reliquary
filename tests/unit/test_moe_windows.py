import pytest

from reliquary.moe.windows import GroupWindows, MissWindows

BASE = "qwen4-35b-a3b"


def _groups(tmp_path):
    return GroupWindows(tmp_path / "groups.sqlite3", size=16, threshold=0.0030)


def test_a_window_decides_only_when_full(tmp_path):
    groups = _groups(tmp_path)
    assert not any(groups.add("5M", BASE, 50, 1000, f"j/{i}") for i in range(15))   # 5 %, but not full
    assert groups.count("5M", BASE) == 15


def test_a_window_over_the_threshold_fails_then_clears(tmp_path):
    groups = _groups(tmp_path)
    verdicts = [groups.add("5M", BASE, 5, 1000, f"j/{i}") for i in range(16)]          # 0.5 %
    assert verdicts == [False] * 15 + [True]
    assert groups.count("5M", BASE) == 0


def test_an_honest_window_passes(tmp_path):
    groups = _groups(tmp_path)
    assert not any(groups.add("5M", BASE, 1, 1000, f"j/{i}") for i in range(16))       # 0.1 %
    assert groups.count("5M", BASE) == 16, "a passing window is kept"


def test_a_passing_window_keeps_sliding(tmp_path):
    groups = _groups(tmp_path)
    assert not any(groups.add("5M", BASE, 1, 1000, f"j/{i}") for i in range(16))       # 0.1 %
    # the last 16: 15 x 1 + 40 over 16 000 cells = 0.34 %; an empty window would not decide
    assert groups.add("5M", BASE, 40, 1000, "j/16")
    assert groups.count("5M", BASE) == 0


def test_the_oldest_sequence_leaves_the_window(tmp_path):
    groups = _groups(tmp_path)
    assert not groups.add("5M", BASE, 45, 1000, "j/0")
    assert not any(groups.add("5M", BASE, 0, 1000, f"j/{i}") for i in range(1, 16))     # 45/16 000 = 0.28 %
    # with j/0 kept: 55/17 000 = 0.32 %; the last 16 alone: 10/16 000
    assert not groups.add("5M", BASE, 10, 1000, "j/16")
    assert groups.count("5M", BASE) == 16


def test_a_sequence_counts_once(tmp_path):
    groups = _groups(tmp_path)
    assert not any(groups.add("5M", BASE, 5, 1000, "j/0") for _ in range(16))
    assert groups.count("5M", BASE) == 1


def test_windows_are_per_base(tmp_path):
    groups = _groups(tmp_path)
    for i in range(8):
        assert not groups.add("5M", BASE, 5, 1000, f"j/{i}")
        assert not groups.add("5M", "other-base", 5, 1000, f"j/{i}")
        assert not groups.add("5N", BASE, 5, 1000, f"j/{i}")
    assert groups.count("5M", BASE) == groups.count("5M", "other-base") == groups.count("5N", BASE) == 8


def test_windows_survive_a_restart(tmp_path):
    groups = _groups(tmp_path)
    for i in range(15):
        groups.add("5M", BASE, 5, 1000, f"j/{i}")
    groups.close()
    assert _groups(tmp_path).add("5M", BASE, 5, 1000, "j/15")


def test_two_misses_in_sixteen_fail(tmp_path):
    misses = MissWindows(tmp_path / "misses.sqlite3")
    assert not misses.record("5M", BASE, True)
    assert not any(misses.record("5M", BASE, False) for _ in range(14))
    assert misses.record("5M", BASE, True)
    assert misses.count("5M", BASE) == 0


def test_one_miss_in_sixteen_passes(tmp_path):
    misses = MissWindows(tmp_path / "misses.sqlite3")
    assert not misses.record("5M", BASE, True)
    assert not any(misses.record("5M", BASE, False) for _ in range(15))
    assert not misses.record("5M", BASE, True), "the first miss left the last 16 requests"
    assert misses.count("5M", BASE) == 16


def test_misses_are_per_base(tmp_path):
    misses = MissWindows(tmp_path / "misses.sqlite3", size=16, limit=2)
    assert not misses.record("5M", BASE, True)
    assert not misses.record("5M", "other-base", True)
    assert not misses.record("5N", BASE, True)
    assert misses.record("5M", BASE, True)


def test_a_failing_window_queues_its_strike_in_the_same_file(tmp_path):
    groups = _groups(tmp_path)
    for i in range(16):
        groups.add("5M", BASE, 5, 1000, f"j/{i}")
    (strike,) = groups.strikes()
    assert (strike.hotkey, strike.base) == ("5M", BASE) and len(strike.failure_id) == 64
    again = GroupWindows(tmp_path / "groups.sqlite3", size=16, threshold=0.0030)       # a restart
    assert again.strikes() == [strike]
    again.struck(strike.failure_id)
    assert again.strikes() == []


def test_a_miss_window_failure_id_is_stable_per_decision(tmp_path):
    misses = MissWindows(tmp_path / "misses.sqlite3")
    misses.record("5M", BASE, True, ref="j/0")
    assert misses.record("5M", BASE, True, ref="j/1")
    (strike,) = misses.strikes()
    other = MissWindows(tmp_path / "other.sqlite3")
    other.record("5M", BASE, True, ref="j/0")
    other.record("5M", BASE, True, ref="j/1")
    assert other.strikes() == [strike], "the same decision, the same failure id"
    misses.queue_strike("5M", BASE, strike.failure_id)                                  # queued twice: once
    assert len(misses.strikes()) == 1


# -- per-sequence allowance ---------------------------------------------------------------------------------------

def test_an_allowance_replaces_cells_times_threshold(tmp_path):
    groups = _groups(tmp_path)
    # 0.5 % over (5 cells of 1000) fails at 0.30 %, but passes when each sequence is allowed 6 cells
    assert not any(groups.add("5M", BASE, 5, 1000, f"j/{i}", allowance=6.0) for i in range(16))
    assert groups.count("5M", BASE) == 16
    other = [groups.add("6N", BASE, 5, 1000, f"j/{i}", allowance=4.9) for i in range(16)]
    assert other == [False] * 15 + [True]


def test_a_missing_allowance_is_cells_times_threshold(tmp_path):
    groups = _groups(tmp_path)
    # 8 x 3 over under a 6-cell allowance, then 8 x 6 over with none (3 cells each): 72 over <= 72 allowed passes
    for i in range(8):
        groups.add("5M", BASE, 3, 1000, f"a/{i}", allowance=6.0)
    assert not any(groups.add("5M", BASE, 6, 1000, f"b/{i}") for i in range(8))
    # one more cell over in the window fails it
    assert groups.add("5M", BASE, 4, 1000, "b/8", allowance=0.0) is True       # drops a/0: 21 + 48 + 4 = 73 > 42 + 24 = 66


def test_a_negative_allowance_is_refused(tmp_path):
    import pytest
    with pytest.raises(ValueError):
        _groups(tmp_path).add("5M", BASE, 1, 1000, "j/0", allowance=-1.0)


def test_a_database_without_the_allowance_column_still_opens(tmp_path):
    import sqlite3
    path = tmp_path / "groups.sqlite3"
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE groups (seq INTEGER PRIMARY KEY AUTOINCREMENT, hotkey TEXT NOT NULL, base TEXT NOT NULL,"
               " ref TEXT NOT NULL, cells_over INTEGER NOT NULL, cells INTEGER NOT NULL, UNIQUE (hotkey, base, ref))")
    db.executemany("INSERT INTO groups(hotkey, base, ref, cells_over, cells) VALUES(?,?,?,?,?)",
                   [("5M", BASE, f"j/{i}", 1, 1000) for i in range(15)])
    db.commit(); db.close()
    groups = GroupWindows(path, size=16, threshold=0.0030)
    assert groups.count("5M", BASE) == 15
    assert groups.add("5M", BASE, 40, 1000, "j/15"), "old rows count at cells x threshold: 55 > 48"


# -- the market's statistic hook: each sequence's allowance from its rows ------------------------------------------

def _books(tmp_path, family):
    from reliquary.moe.routing import routing_shape
    from reliquary.tinker_market.__main__ import routing_books

    return routing_books(family, routing_shape(family), tmp_path, clock=lambda: 0.0)


def _allowances(groups):
    return [row[0] for row in groups.db.execute("SELECT allowance FROM groups ORDER BY seq")]


def test_qwen4s_window_takes_fp8_and_not_four_bits(tmp_path):
    """Cells over measured on 2026-12-29: FP8 0.83 %, at most 1.0 % over 16 answers; GPTQ 4-bit 3.6 %."""
    from reliquary.models.registry import family_by_id

    _, groups, _, on_stats = _books(tmp_path, family_by_id("qwen4-35b-a3b"))
    cells = 2400 * 40
    for k in range(40):
        on_stats("fp8", f"j{k}", 0, int(cells * 0.010), cells, 100)
    assert groups.strikes() == []
    for k in range(16):
        on_stats("int4", f"j{k}", 0, int(cells * 0.036), cells, 100)
    assert [s.hotkey for s in groups.strikes()] == ["int4"]


def test_a_banded_familys_statistic_carries_the_allowance_of_its_rows(tmp_path):
    from dataclasses import replace

    from reliquary.models.registry import family_by_id

    family = family_by_id("qwen4-35b-a3b")
    family = replace(family, moe_audit=replace(family.moe_audit, group_bands=(32768,),
                                               group_thresholds=(0.0030, 0.0040)))
    _, groups, _, on_stats = _books(tmp_path, family)
    on_stats("5M", "j1", 0, 3, 100 * 40, 32700)
    on_stats("5M", "j2", 0, 3, 100 * 40, None)            # first row unknown: cells times the threshold
    on_stats("5M", "j3", 0, 3, 100 * 40 + 1, 32700)       # not whole rows: cells times the threshold
    want = family.moe_audit.group_allowance(first_row=32700, rows=100, layers=40)
    assert _allowances(groups) == [pytest.approx(want), None, None]
    assert want == pytest.approx(40 * (68 * 0.0030 + 32 * 0.0040))


def test_a_family_without_bands_records_no_allowance(tmp_path):
    from dataclasses import replace

    from reliquary.models.registry import family_by_id

    family = family_by_id("qwen4-35b-a3b")
    plain = replace(family, moe_audit=replace(family.moe_audit, group_bands=(), group_thresholds=()))
    _, groups, _, on_stats = _books(tmp_path, plain)
    for k in range(16):
        on_stats("5M", f"j{k}", 0, 12, 4000, 40000)
    assert _allowances(groups) == [None] * 16, "the rule stays cells_over / cells against the threshold"


def test_a_reveal_missed_is_forgiven_only_when_asked_after_the_order_stopped(tmp_path):
    from reliquary.models.registry import family_by_id
    from reliquary.moe.routing import routing_shape
    from reliquary.tinker_market.__main__ import routing_books
    from reliquary.tinker_market.store import Commitment

    family = family_by_id("qwen4-35b-a3b")
    clock = [0.0]
    reveals, _, misses, _ = routing_books(family, routing_shape(family), tmp_path, clock=lambda: clock[0],
                                          stopped_at=lambda job_id: 100.0 if job_id == "j" else None)

    def missed(job, idx, asked_at):
        clock[0] = asked_at
        reveals.request(job, idx, Commitment("5M", "ab" * 32, 3, 4, asked_at))
        clock[0] = asked_at + 10_000
        reveals.sweep()

    count = lambda: misses.db.execute("SELECT COUNT(*) FROM requests").fetchone()[0]  # noqa: E731
    missed("j", 0, 50.0)                                  # asked before the stop: counted
    assert count() == 1
    missed("j", 1, 150.0)                                 # asked after it: not counted
    assert count() == 1
    missed("other", 0, 30_000.0)                          # another job's order is still running
    assert len(list(misses.strikes())) == 1, "j/0 and other/0 reach the limit; j/1 was not counted"


# -- a minimum of cells before the window decides ---------------------------------------------------------------

def _rows_groups(tmp_path, min_cells):
    return GroupWindows(tmp_path / "groups.sqlite3", size=16, threshold=0.0030, min_cells=min_cells)


def test_min_cells_zero_is_the_sequence_window(tmp_path):
    groups = _rows_groups(tmp_path, 0)
    assert [groups.add("5M", BASE, 5, 1000, f"j/{i}") for i in range(16)] == [False] * 15 + [True]


def test_a_window_waits_for_its_cells(tmp_path):
    groups = _rows_groups(tmp_path, 40_000)
    # 16 short sequences at 0.5 %: 16 000 cells, under the minimum, no decision yet
    assert not any(groups.add("5M", BASE, 5, 1000, f"j/{i}") for i in range(16))
    assert groups.count("5M", BASE) == 16
    # sequences keep coming: the window grows past 16 until it holds 40 000 cells, then decides
    verdicts = [groups.add("5M", BASE, 5, 1000, f"k/{i}") for i in range(24)]
    assert verdicts == [False] * 23 + [True]


def test_the_oldest_leaves_only_while_both_minimums_hold(tmp_path):
    groups = _rows_groups(tmp_path, 20_000)
    for i in range(16):
        groups.add("5M", BASE, 0, 1000, f"short/{i}")                 # 16 000 cells
    assert not groups.add("5M", BASE, 0, 10_000, "long/0")            # 26 000 cells, 17 sequences: decides, passes
    # the oldest short one leaves only if 16 sequences and 20 000 cells remain: 25 000 left, so it went
    assert groups.count("5M", BASE) == 16
    # then each add trims back to 16 sequences and 25 000 cells (75 cells allowed at 0.30 %)
    assert groups.add("5M", BASE, 0, 1000, "short/16") is False
    assert groups.add("5M", BASE, 90, 1000, "short/17") is True       # 90 over in the window > 0.30 % x cells


def test_a_negative_minimum_is_refused(tmp_path):
    import pytest
    with pytest.raises(ValueError):
        _rows_groups(tmp_path, -1)


def test_the_market_window_waits_for_the_family_minimum_rows(tmp_path):
    from reliquary.models.registry import family_by_id

    family = family_by_id("qwen4-35b-a3b")
    _, groups, _, _ = _books(tmp_path, family)
    assert family.moe_audit.group_min_rows == 32768
    assert groups.min_cells == 32768 * family.shape.num_layers
    assert groups.early_factor == family.moe_audit.group_early_factor == 2.0


# -- an early decision on a gross excess --------------------------------------------------------------------------

def _early_groups(tmp_path, min_cells, early):
    return GroupWindows(tmp_path / "groups.sqlite3", size=16, threshold=0.0030, min_cells=min_cells,
                        early_factor=early)


def test_a_gross_excess_decides_before_the_cells_minimum(tmp_path):
    groups = _early_groups(tmp_path, 1_000_000, 2.0)
    # 16 sequences at 0.7 %: more than 2 x the 0.30 % allowance, long before 1 000 000 cells
    assert [groups.add("5M", BASE, 7, 1000, f"j/{i}") for i in range(16)] == [False] * 15 + [True]


def test_a_moderate_excess_waits_for_the_cells_minimum(tmp_path):
    groups = _early_groups(tmp_path, 1_000_000, 2.0)
    # 0.5 %: over the threshold, under 2 x: no decision while the window is short of cells
    assert not any(groups.add("5M", BASE, 5, 1000, f"j/{i}") for i in range(40))
    assert groups.count("5M", BASE) == 40


def test_the_early_decision_needs_the_sequences(tmp_path):
    groups = _early_groups(tmp_path, 1_000_000, 2.0)
    assert not any(groups.add("5M", BASE, 100, 1000, f"j/{i}") for i in range(15))


def test_an_early_factor_under_one_is_refused(tmp_path):
    import pytest
    with pytest.raises(ValueError):
        _early_groups(tmp_path, 0, 0.5)
