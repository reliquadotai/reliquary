# tests/unit/test_service_exploration.py

import pytest

from reliquary.constants import M_ROLLOUTS
from reliquary.services.exploration import exploration_cap, exploration_price, exploration_within_cap, training_group_price  # noqa: E402

ORDER = "a" * 64
BEACON = "cd" * 32
DAY = 86400
SALT = b"\x07" * 32


def oid(i: int) -> str:
    return f"{i:064x}"


def test_price_is_15_percent_of_a_nominal_training_group():
    assert training_group_price(0.32, picks_target=7, batch_slots=16) == pytest.approx(0.32 / 112)
    assert exploration_price(0.32, picks_target=7, batch_slots=16, price_bps=1500) == pytest.approx(0.15 * 0.32 / 112)
    assert exploration_cap(0.32, cap_bps=1000) == pytest.approx(0.032)
    price = exploration_price(0.32, picks_target=6, batch_slots=8, price_bps=1500)
    cap = exploration_cap(0.32, cap_bps=1000)
    assert exploration_within_cap(32, price=price, cap=cap)       # 32 x 0.15 / 48 is exactly 10 %
    assert not exploration_within_cap(33, price=price, cap=cap)


def reserve(book, i, *, hotkey="hk", env="math", cap=1.0, amount=0.1, window=1, groups=100, draw_round=None, now=None):
    with book.db:
        return book.reserve(window=window, environment=env, observation_id=oid(i), hotkey=hotkey,
                            prompt_idx=i, amount=amount, cap=cap, draw_round=50 + i if draw_round is None else draw_round,
                            new_hotkey_audit_groups=groups, now=now)


def draw(book, *, env="math", window=1, audit_bps=0, beacon=BEACON):
    with book.db:
        return book.resolve_draws(window, environment=env, beacon_for_round=lambda r: beacon, audit_bps=audit_bps, run_salt=SALT)


def audit(book, i, passed, *, now=1000.0, ban=DAY):
    with book.db:
        return book.record_audit(oid(i), passed=passed, now=now, ban_seconds=ban)


def finalize(book, *, env="math", window=1):
    with book.db:
        return book.finalize_window(window, environment=env)


def states(book, *, env="math", window=1):
    return {int(r["observation_id"], 16): (r["audit"], r["status"]) for r in book.rows(window, environment=env)}


# ---- the single entry point: log and ledger on one connection ----

ENV = "reliquary_dapo_math_v1"
SEEDS = list(range(M_ROLLOUTS))
PRICE, CAP = 0.1, 0.25                                           # two entitlements fit


# ---- round 4 ----

def mark(book, i):
    with book.db:
        book.mark_unaudited(oid(i))


def verdict(book, i, passed, *, now=1000.0, ban=DAY):
    with book.db:
        return book.apply_verdict(oid(i), passed=passed, now=now, ban_seconds=ban)


# ---- Task 7 review: I1 + R17 ----


# ---------------------------------------------------------------- R25: the unaudited reason


# ---------------------------------------------------------------- R31: graded audit sanction

from reliquary.constants import (  # noqa: E402
    SERVICE_REPROBATION_PASSES, SERVICE_STATISTICAL_FAIL_MAX, SERVICE_STATISTICAL_FAIL_WINDOW,
)
from reliquary.services.exploration import AUDIT_FAILURE_STATISTICAL as STAT  # noqa: E402


def _dir(path):
    path.mkdir()
    return path


def concluded(book, i, passed, *, klass=STAT, hotkey="hk", env="math", groups=0, now=1000.0):
    """One drawn row of ``hotkey`` in window ``i`` (alone in its window), then its verdict."""
    assert reserve(book, i, hotkey=hotkey, env=env, window=i, groups=groups) is not None
    draw(book, env=env, window=i, audit_bps=10000)
    with book.db:
        return book.apply_verdict(oid(i), passed=passed, now=now, ban_seconds=DAY, failure_class=klass)


def test_r31_the_constants_are_the_decided_ones():
    assert (SERVICE_REPROBATION_PASSES, SERVICE_STATISTICAL_FAIL_WINDOW, SERVICE_STATISTICAL_FAIL_MAX) == (20, 20, 3)
    from reliquary import constants
    assert not hasattr(constants, "SERVICE_STATISTICAL_FAIL_BAN_BPS")          # replaced by the count rule
