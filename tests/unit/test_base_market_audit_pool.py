from reliquary.base_market.audit_pool import CLEAR_S, DEFAULT_CARD_UNITS_S, MARGIN, AuditPool

# The design's timings, written out so that a change to them fails here.
from reliquary.base_market.audit_pool import DOWN_AFTER_S, MIN_RENTAL_S, UP_AFTER_S, UP_COOLDOWN_S


class Clock:
    def __init__(self, t=10_000.0):
        self.t = t

    def __call__(self):
        return self.t


def backlog_for(cards: float) -> float:
    """The backlog whose clearing alone needs ``cards`` default cards."""
    return cards * DEFAULT_CARD_UNITS_S * CLEAR_S / MARGIN


def _pool():
    clock = Clock()
    return AuditPool(clock=clock), clock


def test_floor_zero_on_an_rl_only_base_and_one_at_once_with_orders():
    pool, clock = _pool()
    assert pool.update(floor=0, backlog_units=0, oldest_s=0)["audit_cards_target"] == 0
    assert pool.update(floor=1, backlog_units=0, oldest_s=0)["audit_cards_target"] == 1


def test_up_waits_for_a_sustained_need_then_steps_by_two():
    pool, clock = _pool()
    pool.update(floor=1, backlog_units=0, oldest_s=0)
    for _ in range(int(UP_AFTER_S // 30)):
        assert pool.update(floor=1, backlog_units=backlog_for(4), oldest_s=10)["audit_cards_target"] == 1
        clock.t += 30
    assert pool.update(floor=1, backlog_units=backlog_for(4), oldest_s=10)["audit_cards_target"] == 3


def test_a_short_spike_adds_nothing():
    pool, clock = _pool()
    pool.update(floor=1, backlog_units=0, oldest_s=0)
    pool.update(floor=1, backlog_units=backlog_for(4), oldest_s=10)
    clock.t += UP_AFTER_S - 10
    pool.update(floor=1, backlog_units=0, oldest_s=0)               # gone before the window
    clock.t += 20
    assert pool.update(floor=1, backlog_units=backlog_for(4), oldest_s=10)["audit_cards_target"] == 1


def test_late_adds_at_once_then_waits_the_cooldown():
    pool, clock = _pool()
    pool.update(floor=1, backlog_units=0, oldest_s=0)
    assert pool.update(floor=1, backlog_units=backlog_for(6), oldest_s=301)["audit_cards_target"] == 3
    clock.t += UP_COOLDOWN_S - 1
    assert pool.update(floor=1, backlog_units=backlog_for(6), oldest_s=400)["audit_cards_target"] == 3
    clock.t += 1
    assert pool.update(floor=1, backlog_units=backlog_for(6), oldest_s=500)["audit_cards_target"] == 5


def _three_cards(pool, clock):
    pool.update(floor=1, backlog_units=0, oldest_s=0)
    pool.update(floor=1, backlog_units=backlog_for(3), oldest_s=301)
    for e in ("c1", "c2", "c3"):
        pool.seen(e)
        clock.t += 1
    assert pool.target == 3


def _keep_alive(pool, *cards):
    for e in cards:
        pool.seen(e)


def test_down_only_after_a_quiet_hour_one_card_the_newest_old_enough():
    pool, clock = _pool()
    _three_cards(pool, clock)
    clock.t += MIN_RENTAL_S
    out = None
    for _ in range(int(DOWN_AFTER_S // 60)):
        _keep_alive(pool, "c1", "c2", "c3")
        out = pool.update(floor=1, backlog_units=0, oldest_s=0)
        assert out["audit_cards_target"] == 3, "not before 20 quiet minutes"
        clock.t += 60
    _keep_alive(pool, "c1", "c2", "c3")
    out = pool.update(floor=1, backlog_units=0, oldest_s=0)
    assert out["audit_cards_target"] == 2 and out["audit_cards_release"] == ["c3"]
    assert pool.draining("c3") and not pool.draining("c1")


def test_a_young_card_is_not_released():
    pool, clock = _pool()
    _three_cards(pool, clock)
    for _ in range(int(DOWN_AFTER_S // 60) + 2):                    # quiet, but every card is young
        _keep_alive(pool, "c1", "c2", "c3")
        out = pool.update(floor=1, backlog_units=0, oldest_s=0)
        clock.t += 60
    assert out["audit_cards_target"] == 3 and out["audit_cards_release"] == []


def test_a_draining_card_is_listed_for_release_only_once_its_leases_are_done():
    pool, clock = _pool()
    _three_cards(pool, clock)
    clock.t += MIN_RENTAL_S
    for _ in range(int(DOWN_AFTER_S // 60) + 1):
        _keep_alive(pool, "c1", "c2", "c3")
        pool.update(floor=1, backlog_units=0, oldest_s=0, leased_by={"c3"})
        clock.t += 60
    _keep_alive(pool, "c1", "c2", "c3")
    assert pool.update(floor=1, backlog_units=0, oldest_s=0, leased_by={"c3"})["audit_cards_release"] == []
    assert pool.update(floor=1, backlog_units=0, oldest_s=0)["audit_cards_release"] == ["c3"]


def test_never_below_the_floor():
    pool, clock = _pool()
    pool.update(floor=1, backlog_units=0, oldest_s=0)
    pool.seen("c1")
    clock.t += MIN_RENTAL_S + DOWN_AFTER_S + 60
    for _ in range(3):
        pool.seen("c1")
        out = pool.update(floor=1, backlog_units=0, oldest_s=0)
        clock.t += DOWN_AFTER_S
    assert out["audit_cards_target"] == 1 and out["audit_cards_release"] == []


def test_the_last_card_goes_after_a_quiet_hour_without_orders():
    pool, clock = _pool()
    for _ in range(90):                                             # an order runs: two cards at work
        clock.t += 60
        for e in ("c1", "c2"):
            pool.scored(e, 60 * DEFAULT_CARD_UNITS_S / 2, 30.0)
        assert pool.update(floor=2, backlog_units=0, oldest_s=0)["audit_cards_target"] == 2
    targets = []
    for _ in range(int(3 * DOWN_AFTER_S // 60)):                    # then none
        clock.t += 60
        _keep_alive(pool, *(e for e in pool.live() if not pool.draining(e)))
        targets.append(pool.update(floor=0, backlog_units=0, oldest_s=0)["audit_cards_target"])
    assert sorted(set(targets), reverse=True) == [2, 1, 0] and targets[-1] == 0
    # A last item to audit still asks for a card.
    assert pool.update(floor=0, backlog_units=1.0, oldest_s=301)["audit_cards_target"] == 1


def test_measured_card_speed_replaces_the_default():
    pool, clock = _pool()
    pool.scored("c1", units=2_000_000, busy_s=100.0)                # 20 000 units/s
    out = pool.update(floor=1, backlog_units=0, oldest_s=0)
    assert out["audit_card_units_s"] == 20_000.0
    assert pool.update(floor=1, backlog_units=0, oldest_s=0)["audit_cards_live"] == 1


def test_audited_throughput_counts_as_demand():
    pool, clock = _pool()
    pool.update(floor=1, backlog_units=0, oldest_s=0)
    for _ in range(40):                                             # 3 default cards of work, steadily
        clock.t += 60
        pool.scored("c1", units=3 * DEFAULT_CARD_UNITS_S * 60, busy_s=180.0)   # one card at the default speed
        out = pool.update(floor=1, backlog_units=0, oldest_s=0)
    assert out["audit_demand_units_s"] > 2.5 * DEFAULT_CARD_UNITS_S and out["audit_cards_target"] >= 3


def test_a_silent_card_drops_out_of_the_live_count():
    pool, clock = _pool()
    pool.seen("c1")
    assert pool.update(floor=1, backlog_units=0, oldest_s=0)["audit_cards_live"] == 1
    clock.t += 121
    assert pool.update(floor=1, backlog_units=0, oldest_s=0)["audit_cards_live"] == 0


def test_the_live_card_ids_are_published():
    pool, clock = _pool()
    pool.seen("c2")
    pool.seen("c1")
    assert pool.update(floor=1, backlog_units=0, oldest_s=0)["audit_cards_live_ids"] == ["c1", "c2"]
    clock.t += 121
    pool.seen("c2")
    assert pool.update(floor=1, backlog_units=0, oldest_s=0)["audit_cards_live_ids"] == ["c2"]


def test_the_target_stops_at_what_the_platform_rents():
    """2026-12-23: a backlog late for hours raised the target to 403 cards; the platform rents 8, and the target
    came down one card per 20 minutes, keeping every card long after the backlog."""
    from reliquary.base_market.audit_pool import MAX_CARDS, UP_COOLDOWN_S, AuditPool

    t = [0.0]
    pool = AuditPool(clock=lambda: t[0])
    for _ in range(200):
        pool.update(floor=1, backlog_units=50_000_000, oldest_s=10_000)
        t[0] += UP_COOLDOWN_S + 1
    assert pool.target == MAX_CARDS
