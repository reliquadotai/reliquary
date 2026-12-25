"""A miner's USD offer as the pool share per work unit its verdicts carry (``lease_price``): the corpus settler
pays each lease that price (pay as bid, collector rail), and the payer turns shares back into alpha."""
from __future__ import annotations


def usd_to_share(usd_per_munits: float, *, usd_per_alpha: float, miner_alpha_per_period: float) -> float:
    return usd_per_munits / 1e6 / usd_per_alpha / miner_alpha_per_period


def lease_terms(admission, hotkey: str, *, usd_per_alpha: float, miner_alpha_per_period: float) -> tuple[float, float]:
    """(share per unit, USD per M units) a lease is paid at, fixed when it is taken: the hotkey's own offer, or the
    ceiling for one without."""
    usd = admission.offer_of(hotkey)
    if usd is None:
        usd = admission.ceiling_usd
    return usd_to_share(usd, usd_per_alpha=usd_per_alpha, miner_alpha_per_period=miner_alpha_per_period), usd
