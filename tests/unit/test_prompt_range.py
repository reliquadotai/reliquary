"""Per-window prompt range: deterministic, per-env, half-open, tiny-env no-op."""


def test_prompt_range_constants_exist():
    from reliquary.constants import (
        PROMPT_RANGE_SIZE,
        PROMPT_RANGE_ENFORCE_FROM_WINDOW,
    )
    assert isinstance(PROMPT_RANGE_SIZE, int) and PROMPT_RANGE_SIZE > 0
    # Default is a "never enforce" sentinel so the code ships disabled.
    assert PROMPT_RANGE_ENFORCE_FROM_WINDOW >= 2 ** 62


def test_reject_reason_out_of_range_value():
    from reliquary.protocol.submission import RejectReason
    assert RejectReason.PROMPT_OUT_OF_RANGE.value == "prompt_out_of_range"
