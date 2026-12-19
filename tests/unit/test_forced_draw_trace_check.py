"""The GPU trace check must flag every way a forced position can go wrong, and only those."""

from scripts.forced_draw_trace_check import check_trace


def _trace(key, picks, start=0):
    return [{"prompt_idx": key[0], "rollout_index": key[1], "position": start + j, "pick": p}
            for j, p in enumerate(picks)]


def test_a_complete_trace_passes():
    rollouts = {(0, 0): (0, [5, 6, 7]), (0, 1): (4, [9, 9])}
    lines = _trace((0, 1), [9, 9], start=4) + _trace((0, 0), [5, 6, 7])

    assert check_trace(rollouts, lines) == (5, None)


def test_the_discarded_step_after_a_stop_is_allowed():
    lines = _trace((0, 0), [5, 6, 7, 1])     # position 3 == output length: vLLM's async step, thrown away

    assert check_trace({(0, 0): (0, [5, 6, 7])}, lines) == (3, None)


def test_two_positions_past_the_output_fail():
    lines = _trace((0, 0), [5, 6, 7, 1, 1])

    assert check_trace({(0, 0): (0, [5, 6, 7])}, lines)[1] == (0, 0, 4, "past the output")


def test_a_missing_position_fails():
    lines = _trace((0, 0), [5]) + _trace((0, 0), [7], start=2)

    assert check_trace({(0, 0): (0, [5, 6, 7])}, lines)[1] == (0, 0, 1, "missing")


def test_a_pick_that_differs_from_the_output_fails():
    lines = _trace((0, 0), [5, 8, 7])

    assert check_trace({(0, 0): (0, [5, 6, 7])}, lines)[1] == (0, 0, 1, "pick differs from output")


def test_a_repeated_position_fails():
    lines = _trace((0, 0), [5, 6]) + _trace((0, 0), [6, 7], start=1)

    assert check_trace({(0, 0): (0, [5, 6, 7])}, lines)[1] == (0, 0, 1, "repeated")


def test_a_position_before_the_base_offset_fails():
    lines = _trace((0, 0), [1], start=3) + _trace((0, 0), [5, 6], start=4)

    assert check_trace({(0, 0): (4, [5, 6])}, lines)[1] == (0, 0, 3, "before base_offset")


def test_a_rollout_with_no_trace_fails():
    assert check_trace({(2, 1): (0, [5])}, [])[1] == (2, 1, 0, "missing")
