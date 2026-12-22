"""The yield quota behind the RL engagements' quota hook: checked again under the issuer lock, sized by the
fleet, its index fed by the issuer's events and rebuilt at start."""
import asyncio

import pytest

attest = pytest.importorskip("reliquary_sandbox.attest")

from reliquary.sandbox.fleet import HEARTBEAT_MAX_AGE_S  # noqa: E402
from reliquary.sandbox.routes import REFUSAL_STATUS  # noqa: E402
from reliquary.sandbox.sessions import FanOutEvents, Refusal  # noqa: E402
from tests.unit.sandbox_fixtures import NOW  # noqa: E402


class Ledger:
    def snapshot(self):
        return {}


def test_the_refusals_are_throttles_for_the_miner():
    assert {REFUSAL_STATUS[r] for r in ("quota_live", "quota_opens", "quota_pool", "quota_pool_opens")} == {429}


def test_fan_out_events_tell_every_listener():
    seen = []

    class Listener:
        def opened(self, record):
            seen.append(record)

        def closed(self, record, final):
            raise RuntimeError("one listener fails")

    class Refusing(Listener):
        def refused(self, hotkey, engagement, refusal):
            seen.append(("refused", hotkey))

    events = FanOutEvents(Listener(), None, Refusing())
    events.opened("r")
    events.closed("r", None)
    events.refused("5Hot", {}, Refusal("x", {}))                 # a listener without ``refused`` is skipped
    assert seen == ["r", "r", ("refused", "5Hot")] and len(events.listeners) == 2


def test_the_fleet_counts_the_session_slots_of_its_fresh_machines(tmp_path):
    from tests.unit.sandbox_fixtures import ADDRESS, capacity_report
    from tests.unit.test_sandbox_fleet import make

    fleet, machine, served, _clock = make(tmp_path)
    assert fleet.session_capacity() == 0                                    # no report yet
    served[ADDRESS] = capacity_report(machine, at=NOW)
    asyncio.run(fleet.poll_once())
    reported = sum(document["capacity"] for document in fleet._reports.values())
    assert reported > 0 and fleet.session_capacity() == reported
    assert fleet.directory_ready(NOW + HEARTBEAT_MAX_AGE_S + 1)
    assert fleet.session_capacity(now=NOW + HEARTBEAT_MAX_AGE_S + 1) == 0   # a stale report counts nothing
    fleet.drained.add(next(iter(fleet._reports)))
    assert fleet.session_capacity() == 0                                    # nor a drained machine


# --- the real quota through the real issuer ---


def test_an_env_name_with_two_group_sizes_is_refused():
    from types import SimpleNamespace

    from reliquary.validator.rl_sandbox_wiring import episode_group_sizes

    a, b = SimpleNamespace(sandbox_env="sb", pool_seeds=32), SimpleNamespace(sandbox_env="sb", pool_seeds=16)
    assert episode_group_sizes({"a": a}) == {"a": 16, "sb": 16}
    assert episode_group_sizes({"a": a, "a2": a}) == {"a": 16, "a2": 16, "sb": 16}
    with pytest.raises(ValueError, match="two group sizes"):
        episode_group_sizes({"a": a, "b": b})
