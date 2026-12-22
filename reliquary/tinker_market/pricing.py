"""A Tinker market's price auction: the shared ``corpus.token_auction.TokenAuction`` (the one corpus orders and
hosted RL price by), on the market's jobs (docs/tinker-market-pricing-plan.md, P2).

* **Unit.** One lease of the auction is one job (one prompt, its ``num_samples`` sequences). An offer's capacity is
  the jobs its hotkey holds at once.
* **Budget.** The jobs the gateway wants now: queued plus leased (``JobBoard.demand``). A customer's step arrives at
  once; the budget follows it at once, with no thermostat.
* **Holdings.** The jobs each hotkey holds (``JobBoard.holdings``).
* **Terms.** A job is paid the higher of its holder's offer and the price of the moment (``TokenAuction.admit``);
  its lease lasts its holder's measured delivery time within [floor, the board's rule] (``lease_seconds``).
* **Lapses.** A lease that ends without a submission charges its holder price x the mean job tokens
  (``lease_ended``), taken back from its next paid verdicts (``take_debit``), unless the lease lived through our
  downtime or the gateway was quiet (``JobBoard.outage``).

Modes (``RELIQUARY_TINKER_PRICING``): ``off``, nothing; ``shadow`` (default), everything computed and logged, the
leases and the pay as without it; ``on``, applied. A hotkey with no offer is served at the ceiling in every mode
(``compat``) until the miners' release posts offers.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

from reliquary.corpus import token_auction as ta

logger = logging.getLogger(__name__)

MODE_ENV = "RELIQUARY_TINKER_PRICING"
MODES = ("off", "shadow", "on")
DEFAULT_MODE = "shadow"
MARKET_SUFFIX = "tinker"
SHADOW_LOG_EVERY_S = 60.0


@dataclass(frozen=True, slots=True)
class Grant:
    """What a job was leased at: ``price``/``offer`` (pool share per token), ``reserved`` (an auction reservation
    to give back), ``compat`` (a hotkey without an offer, served at the ceiling)."""
    price: float
    offer: float | None
    reserved: ta.Terms | None = None
    compat: bool = False
