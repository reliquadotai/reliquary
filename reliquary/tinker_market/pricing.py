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
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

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


def pricing_mode_of(env: Mapping[str, str] = os.environ) -> str:
    mode = str(env.get(MODE_ENV, "") or DEFAULT_MODE).strip().lower()
    return mode if mode in MODES else DEFAULT_MODE


class TinkerPricing:
    def __init__(self, auction: ta.TokenAuction, *, mode: str = DEFAULT_MODE,
                 clock: Callable[[], float] = time.time) -> None:
        if mode not in MODES:
            raise ValueError(f"pricing mode {mode!r}")
        self.auction = auction
        self.mode = mode
        self.ceiling = float(auction.params.ceiling)
        self._clock = clock
        self._shadow: dict[str, int] = {}
        self._shadow_logged = clock()

    @property
    def applied(self) -> bool:
        return self.mode == "on"

    # ---- leasing -------------------------------------------------------------------------------------------
    def admit(self, hotkey: str) -> Grant | str:
        """One job for ``hotkey``: its grant, or the auction's refusal (only refused when applied)."""
        verdict = self.auction.admit(hotkey)
        if isinstance(verdict, ta.Terms):
            if self.mode == "shadow":           # computed, not applied: paid at the ceiling as without it
                self._note("granted")
                return Grant(self.ceiling, self.ceiling, reserved=verdict)
            return Grant(verdict.price, verdict.offer, reserved=verdict)
        if verdict == ta.NO_ASK:                # no offer posted yet (miners before the release): the ceiling
            self._note("no_ask")
            return Grant(self.ceiling, self.ceiling, compat=True)
        self._note(str(verdict))
        if self.mode == "shadow":
            return Grant(self.ceiling, self.ceiling)
        return str(verdict)

    def granted(self, grant: Grant) -> None:
        """The job is leased (held from now on): the auction's reservation is over."""
        if grant.reserved is not None:
            self.auction.unreserve(grant.reserved)

    def lease_seconds(self, hotkey: str, default: float, held: int) -> float:
        measured = self.auction.lease_seconds(hotkey, default, held=held)
        return measured if self.applied else float(default)

    # ---- outcomes ------------------------------------------------------------------------------------------
    def delivered(self, hotkey: str, *, seconds: float, offer: float | None, tokens: int) -> None:
        self.auction.observe_delivery(hotkey, seconds, offer=offer, tokens=tokens)
        self.auction.observe_tokens(tokens)

    def lapsed(self, hotkey: str, price: float | None, held_fraction: float = 1.0) -> None:
        """A lease ended without a submission, by its miner's fault (not ours)."""
        if self.applied:
            self.auction.lease_ended(hotkey, price, held_fraction)
        else:
            self._note("lapse")

    def take_debit(self, hotkey: str, value: float) -> float:
        """Debt taken back from a paid verdict worth ``value`` (pool share); nothing unless applied."""
        return self.auction.take_debit(hotkey, value) if self.applied else 0.0

    # ---- views ---------------------------------------------------------------------------------------------
    def view(self, hotkey: str | None = None) -> dict:
        return {"pricing": self.mode} | self.auction.view(hotkey)

    def _note(self, what: str) -> None:
        if self.mode != "shadow":
            return
        self._shadow[what] = self._shadow.get(what, 0) + 1
        now = self._clock()
        if now - self._shadow_logged >= SHADOW_LOG_EVERY_S:
            logger.info("tinker pricing (shadow): %s; %s", dict(sorted(self._shadow.items())),
                        self.auction.view().get("price_alpha_per_mtoken"))
            self._shadow, self._shadow_logged = {}, now


def build_pricing(params: Mapping | None, *, model_id: str, task_id: str, state_dir: str | Path,
                  demand: Callable[[], int], holdings: Callable[[], Mapping[str, int]],
                  mean_tokens: float = 1000.0, mode: str | None = None,
                  clock: Callable[[], float] = time.time) -> TinkerPricing | None:
    """The market's pricing from its registry params (``pricing: auction``); None when off, undeclared or invalid
    (logged: the registry refuses invalid params, this only guards an older one)."""
    mode = mode or pricing_mode_of()
    if mode == "off":
        return None
    try:
        if ta.pricing_mode(params) != ta.PRICING_AUCTION:
            return None
        declared = ta.auction_params(params)
    except ValueError:
        logger.exception("tinker pricing: invalid pricing params; the market pays at the ceiling")
        return None
    if declared is None:
        return None
    auction = ta.TokenAuction(declared, clock=clock, budget=demand, holdings=holdings, mean_tokens=mean_tokens,
                              state_path=ta.state_path_in(state_dir, f"{task_id}-auction"),
                              market_name=f"{model_id}|{MARKET_SUFFIX}", job_id=task_id)
    logger.info("tinker pricing for %s: %s (ceiling %.3g alpha/Mtok)", task_id, mode,
                declared.alpha_of(declared.ceiling))
    return TinkerPricing(auction, mode=mode, clock=clock)
