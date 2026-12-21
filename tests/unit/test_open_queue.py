"""The fair open queue of RL sandbox sessions at saturation."""
import asyncio
from types import SimpleNamespace

import pytest

attest = pytest.importorskip("reliquary_sandbox.attest")
from reliquary.sandbox.routes import REFUSAL_STATUS  # noqa: E402
from reliquary.sandbox.sessions import _placement_class  # noqa: E402
from tests.unit.sandbox_fixtures import ADDRESS, MACHINE  # noqa: E402
from tests.unit.test_rl_engagements import HOTKEY, engagement  # noqa: E402
from tests.unit.test_sandbox_fleet import make  # noqa: E402

A, B = ("env-a", 500, 1), ("env-b", 500, 1)          # placement classes (env, cpu_millis, memory_bytes)


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


# --- the queue alone -------------------------------------------------------------------------------------------


# --- the issuer with the queue ---------------------------------------------------------------------------------

def opening(env, seed, request_id):
    return asyncio.ensure_future(env.issuer.open(hotkey=HOTKEY, request_id=request_id,
                                                 engagement=engagement(env.precommit, seed)))


async def until(predicate, seconds=2.0):
    for _ in range(int(seconds / 0.01)):
        if predicate():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition never met")


class Refusals:
    def __init__(self):
        self.seen = []

    def opened(self, record):
        pass

    def closed(self, record, final):
        pass

    def refused(self, hotkey, engagement, refusal):
        self.seen.append(refusal.reason)


def test_the_queue_refusals_are_retried_by_the_miner():
    assert REFUSAL_STATUS["sandbox_saturated"] == REFUSAL_STATUS["open_queue_full"] == 503
    assert REFUSAL_STATUS["open_queue_key_full"] == REFUSAL_STATUS["open_queued"] == 429
    assert REFUSAL_STATUS["task_unplaceable"] == 409


def test_the_poll_listener_fires_on_an_early_return_too(tmp_path):
    fleet, _machine, _served, _clock = make(tmp_path)        # no machine answers: poll_once returns early
    calls = []
    fleet.on_polled = lambda: calls.append(1)
    asyncio.run(fleet.poll_once())
    assert calls == [1]


# --- the fleet cannot always judge, coalesced sweeps, the head's hold, the room checks ----------------------


from reliquary.sandbox.fleet import HEARTBEAT_MAX_AGE_S  # noqa: E402
from reliquary.sandbox.sessions import _tier  # noqa: E402
from tests.unit.sandbox_fixtures import capacity_report, machine_document, signer  # noqa: E402
from tests.unit.test_sandbox_fleet import PICK  # noqa: E402


def test_the_fleet_answers_cannot_judge_for_our_outages_and_never_only_from_fresh_reports(tmp_path):
    fleet, machine, served, clock = make(tmp_path)
    now = clock.now
    assert fleet.could_place(**PICK, now=now) is None              # a start: no report accepted yet
    served[ADDRESS] = capacity_report(machine, at=now)
    asyncio.run(fleet.poll_once())
    assert fleet.could_place(**PICK, now=now) is True
    assert fleet.could_place(**{**PICK, "image": "other@sha256:" + "b" * 64}, now=now) is False   # never
    fleet.drained.add(MACHINE)                                       # its holder drained for a moment
    assert fleet.could_place(**PICK, now=now) is None
    fleet.drained.discard(MACHINE)
    assert fleet.could_place(**PICK, now=now + HEARTBEAT_MAX_AGE_S + 1) is None    # every report stale
    served.clear()                                                   # no machine answers: our egress
    asyncio.run(fleet.poll_once())
    assert fleet._egress_suspect and fleet.could_place(**PICK, now=now) is None


def test_the_fleet_never_and_unknown_follow_what_each_machine_last_reported(tmp_path):
    fleet, machine, served, clock = make(tmp_path)
    served[ADDRESS] = capacity_report(machine, at=clock.now, images=())
    asyncio.run(fleet.poll_once())
    assert fleet.could_place(**PICK, now=clock.now) is False         # fresh, and it does not serve the image
    fleet.drained.add(MACHINE)
    assert fleet.could_place(**PICK, now=clock.now) is None          # no fresh report left: cannot judge


def test_a_drained_or_stale_image_holder_is_cannot_judge_beside_a_fresh_machine_without_it(tmp_path):
    one, two = signer(tmp_path, "a", "ka"), signer(tmp_path, "b", "kb")
    documents = [machine_document(one, machine_id="m-a", address="http://a:1"),
                 machine_document(two, machine_id="m-b", address="http://b:1")]
    fleet, _, served, clock = make(tmp_path, documents=documents)
    served["http://a:1"] = capacity_report(one, at=clock.now, machine_id="m-a", address="http://a:1")
    served["http://b:1"] = capacity_report(two, at=clock.now, machine_id="m-b", address="http://b:1", images=())
    asyncio.run(fleet.poll_once())
    assert fleet.could_place(**PICK, now=clock.now) is True
    fleet.drained.add("m-a")                         # the image's only holder drained; m-b fresh, without it
    assert fleet.could_place(**PICK, now=clock.now) is None
    fleet.drained.discard("m-a")
    fleet._reports["m-a"]["at"] = clock.now - HEARTBEAT_MAX_AGE_S - 5         # its report went stale
    assert fleet.could_place(**PICK, now=clock.now) is None


def test_reservations_are_classed_by_tier():
    assert [_tier(v) for v in (1, 1000, 1024, 1500, 2048, 3000)] == [1, 1024, 1024, 2048, 2048, 4096]
    assert _tier(None) is None and _tier(0) == 0

    def cls(cpu, mem):
        return _placement_class(SimpleNamespace(env="e", image="i", reserve={"cpu_millis": cpu, "memory_bytes": mem}))
    assert cls(1500, 3 << 30) == cls(1800, (7 << 30) // 2)     # per-task reservations share a few classes
    assert cls(1500, 3 << 30) != cls(4000, 3 << 30)


# --- a fleet with CPUs: big and small reservations -------------------------------------------------------------


class VirtualTimeLoop(asyncio.SelectorEventLoop):
    """An event loop on a virtual clock: when nothing is ready it jumps to its next timer instead of sleeping, so a
    timed simulation runs the same way whatever the machine's load (no wall clock anywhere)."""

    def __init__(self):
        super().__init__()
        self._now = 0.0
        real = self._selector.select

        def select(timeout=None):
            events = real(0)
            if not events and timeout is None:
                # Nothing ready, no timer: every task waits on another. Fail now, never hang to the file's timeout.
                raise RuntimeError("the simulation deadlocked: nothing ready and no timer pending")
            if not events and timeout:
                self._now += timeout
            return events
        self._selector.select = select

    def time(self):
        return self._now


def run_virtual(coroutine):
    loop = VirtualTimeLoop()
    try:
        return loop.run_until_complete(coroutine)
    finally:
        try:
            loop.run_until_complete(loop.shutdown_asyncgens())
        finally:
            loop.close()


def test_a_deadlocked_simulation_fails_at_once():
    async def stuck():
        await asyncio.get_running_loop().create_future()           # nobody ever sets it, and no timer is pending

    with pytest.raises(RuntimeError, match="deadlocked"):
        run_virtual(stuck())
