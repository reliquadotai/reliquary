"""Order contracts: on an order whose samples have a long tail, a lease covers the longest sample at the hotkey's
own speed, not only the times its (mostly short) deliveries took.

2026-12-12, order-gen-6d529d4e (max_new_tokens 32 768): leases sized on delivery times (~558 s) forced the
reference miner down to 9 concurrent requests so a 32k-token sample could still finish in time: KV cache 4 % used,
~1/5 to 1/10 of the card's throughput at full batch."""
from __future__ import annotations

import itertools

import pytest

from tests.unit.contract_helpers import FakeDemand, close_window, make_contracts
from reliquary.corpus.order_contracts import LEASE_FIT_DELIVERIES, LEASE_TAIL_FACTOR

LONGEST = 32768
ORDER_LEASE = 4 * 3600.0
LONG_TAIL = [800, 1500, 2200, 3000, 3000, 4000, 6000, 9000, 16000, 32768]


def _contracted(**kw):
    kw.setdefault("job_lease_seconds", ORDER_LEASE)
    kw.setdefault("max_sample_tokens", LONGEST)
    c, clock, standing, book = make_contracts(slots=16, market="org/Model-9B|turn", demand=FakeDemand(16), **kw)
    c.post_ask("A", 0.1, 8)
    c.post_ask("B", 0.1, 8)
    close_window(c, clock)
    return c, clock, standing, book


def _deliver(c, hotkey, n, *, v, wait=2.0, lengths=LONG_TAIL):
    for tokens in itertools.islice(itertools.cycle(lengths), n):
        c.observe_delivery(hotkey, wait + tokens / v, tokens=tokens)


def _covering_longest(v, wait=2.0):
    return LEASE_TAIL_FACTOR * (wait + LONGEST / v)


def test_a_long_tail_lease_covers_the_longest_sample_at_the_hotkeys_speed():
    c, _, _, _ = _contracted()
    _deliver(c, "A", 30, v=40.0)                    # a full batch: 40 tok/s per request
    granted = c.lease_seconds("A", ORDER_LEASE)
    assert granted == pytest.approx(_covering_longest(40.0), rel=1e-6)
    assert granted > 2.0 + LONGEST / 40.0           # a 32k sample finishes inside it


def test_the_token_lease_never_outlasts_the_orders_own_lease():
    c, _, _, _ = _contracted()
    _deliver(c, "A", 30, v=4.0)                     # 32k at 4 tok/s: far past the cap
    assert c.lease_seconds("A", 3600.0) == 3600.0


def test_a_newcomer_leases_on_every_hotkeys_speed():
    c, _, _, _ = _contracted()
    _deliver(c, "A", 30, v=40.0)
    assert c.lease_seconds("B", ORDER_LEASE) == pytest.approx(_covering_longest(40.0), rel=1e-6)


def test_a_hotkey_that_raises_its_batch_gets_leases_that_follow_it():
    c, _, _, _ = _contracted()
    _deliver(c, "A", 30, v=80.0)                    # few requests at once
    _deliver(c, "A", LEASE_FIT_DELIVERIES, v=30.0)  # then a full batch
    assert c.lease_seconds("A", ORDER_LEASE) == pytest.approx(_covering_longest(30.0), rel=1e-6)


def test_samples_of_alike_lengths_keep_the_time_rule():
    c, _, _, _ = _contracted()
    _deliver(c, "A", 30, v=40.0, lengths=[2000, 2050, 1980, 2020])   # no tail: nothing to extrapolate
    times = sorted(2.0 + t / 40.0 for t in [2000, 2050, 1980, 2020])
    assert c.lease_seconds("A", ORDER_LEASE) == pytest.approx(max(300.0, 1.5 * times[-1]), rel=1e-6)


def test_without_the_orders_longest_sample_the_time_rule_stays():
    c, _, _, _ = _contracted(max_sample_tokens=None)
    _deliver(c, "A", 30, v=40.0)
    assert c.lease_seconds("A", ORDER_LEASE) < _covering_longest(40.0)


def test_deliveries_without_token_counts_keep_the_time_rule():
    c, _, _, _ = _contracted()
    for _ in range(30):
        c.observe_delivery("A", 200.0)
    assert c.lease_seconds("A", ORDER_LEASE) == 400.0


def test_a_restart_keeps_the_speed_its_leases_follow():
    c, clock, standing, book = _contracted()
    _deliver(c, "A", 30, v=40.0)
    again, _, _, _ = make_contracts(slots=16, market="org/Model-9B|turn", demand=FakeDemand(16), clock=clock,
                                    standing=standing, book=book, job_lease_seconds=ORDER_LEASE,
                                    max_sample_tokens=LONGEST)
    again.restore(c.snapshot())
    assert again.lease_seconds("A", ORDER_LEASE) == pytest.approx(_covering_longest(40.0), rel=1e-6)
