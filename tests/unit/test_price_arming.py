"""The window pool follows the price: each environment's cap, scaled by its own price."""

from __future__ import annotations




ENVIRONMENTS = ["openmathinstruct", "opencodeinstruct", "reliquary_logic_v2"]

SIGNAL = {
    "window_open_round": 0,
    "window_close_round": 1000,
    "collect_ready_round": 100,
    "collect_ready_round_by_environment": {"openmathinstruct": 100},
}


def test_the_price_is_armed_by_default():
    import reliquary.constants as constants

    assert constants.EMISSION_PRICE_ARMED is True
