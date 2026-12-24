"""Throughput ordering among EQUAL-difficulty candidates (v3 profile only).

A tie-break never trades against training utility — difficulty ranks first, so
this only orders submissions already judged equally useful. Ordering those by
arrival round penalises long generation, which is precisely what the 4B does.
"""

import pytest

from reliquary.protocol.profiles import PROFILES

CAP = 15616
BUCKET = 50


def test_only_v3_carries_the_tiebreak():
    """v2 is the deployed 2B ordering and must stay untouched; the rule is part
    of the versioned profile so a miner reads which contract applies."""
    assert PROFILES["qwen35-2b-auction-v2"].throughput_tiebreak is None
    v3 = PROFILES["qwen35-4b-auction-v3"].throughput_tiebreak
    assert v3 is not None
    assert v3.token_cap == 15616


def test_contract_publishes_the_tiebreak_to_miners():
    contract = PROFILES["qwen35-4b-auction-v3"].to_generation_contract()
    assert contract["throughput_tiebreak"]["token_cap"] == 15616
    assert PROFILES["qwen35-2b-auction-v2"].to_generation_contract()[
        "throughput_tiebreak"
    ] is None
