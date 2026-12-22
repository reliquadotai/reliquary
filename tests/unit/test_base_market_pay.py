"""USD offers to pool share on the per-base market (LoRA market phase 1)."""
import pytest

from reliquary.base_market.admission import Admission
from reliquary.base_market.pay import lease_terms, usd_to_share
from reliquary.base_market.trust import TrustRamp


def test_usd_to_share_round_trip():
    share = usd_to_share(0.29, usd_per_alpha=0.85, miner_alpha_per_period=118.8)
    assert share * 1e6 * 0.85 * 118.8 == pytest.approx(0.29, rel=1e-12)


def test_lease_terms_use_own_offer_and_compat_gets_ceiling():
    a = Admission(ceiling_usd=0.50, reliability=lambda hk: 1.0, trust=TrustRamp(), clock=lambda: 0.0)
    a.post("a", 0.20)
    kw = {"usd_per_alpha": 1.0, "miner_alpha_per_period": 100.0}
    assert lease_terms(a, "a", compat=False, **kw) == (usd_to_share(0.20, **kw), 0.20)
    assert lease_terms(a, "old", compat=True, **kw) == (usd_to_share(0.50, **kw), 0.50)
    assert lease_terms(a, "old", compat=False, **kw) is None
