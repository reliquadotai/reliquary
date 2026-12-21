"""Bounded miner state is additive and preserves the legacy state contract."""

import pytest
from reliquary.protocol.submission import decode_cooldown_bitmap  # noqa: E402


def test_cooldown_bitmap_rejects_noncanonical_tail_bits():
    # A five-bit range leaves the upper three bits of its final byte unused.
    with pytest.raises(ValueError, match="out-of-range bits"):
        decode_cooldown_bitmap("gA==", (0, 5))
