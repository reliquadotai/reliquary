"""Mortal transaction eras shared by the collector and its burner."""

BIRTH_LAG_BLOCKS = 8


def birth_block(tip: int, era_period: int) -> int:
    """Start just before the finalized head so a node slightly behind it can accept the signature."""
    return max(1, int(tip) - min(BIRTH_LAG_BLOCKS, era_period // 8))
