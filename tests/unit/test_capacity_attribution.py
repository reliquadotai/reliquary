"""A saturation gives a capacity verdict only when others held the capacity."""
import asyncio

import pytest

attest = pytest.importorskip("reliquary_sandbox.attest")

from reliquary.sandbox.sessions import LIVE, SandboxPolicy, SessionBook  # noqa: E402
from tests.unit.sandbox_fixtures import MACHINE, NOW  # noqa: E402
from tests.unit.test_rl_engagements import HOTKEY, engagement  # noqa: E402
from tests.unit.test_rl_episode_wiring import _record  # noqa: E402

RECEIPT = {"document": {"kind": "open_refusal", "machine_id": MACHINE, "key_id": "k1", "session_id": "s",
                        "token_sha256": "a" * 64, "reason": "no_free_slot", "at": 1}, "signature": "sig"}


def refused(env, seed):
    env.issuer._fleet.placement = None                  # no room now; the machine could take it later
    return asyncio.run(env.issuer.open(hotkey=HOTKEY, request_id=f"{seed:032x}",
                                       engagement=engagement(env.precommit, seed)))


def test_the_book_counts_who_holds_a_machine_from_an_index():
    book = SessionBook(SandboxPolicy())
    for n, hotkey in enumerate(("5A", "5A", "5B")):
        record = _record(f"s-{n}", sha="f" * 64, hotkey=hotkey, state=LIVE, seed=n, issued_at=NOW - 60,
                         expires_at=NOW + 600)
        record.machine_id = MACHINE
        book.add(record)
    assert book.held_on((MACHINE,), NOW) == {"5A": 2, "5B": 1}
    assert book.held_on(("other",), NOW) == {}
    assert book.held_on_precommit((MACHINE,), NOW, book.get("s-0").engagement) == 3
    assert book.held_on_precommit(("other",), NOW, book.get("s-0").engagement) == 0
    book.get("s-0").state = "closed"
    assert book.held_on((MACHINE,), NOW) == {"5A": 1, "5B": 1}
    book.prune(NOW + 3 * 86_400)                          # pruned records leave the machine index
    assert "s-0" not in book._by_machine.get(MACHINE, set())


@pytest.mark.parametrize("free, listed, load", [(4, 0, 0), (1, 0, 3), (4, 2, 2), (3, 3, 3)])
def test_a_machines_reported_load_is_its_used_slots_or_listed_sessions(tmp_path, free, listed, load):
    from tests.unit.sandbox_fixtures import ADDRESS, capacity_report
    from tests.unit.test_fleet_resources import RESOURCES
    from tests.unit.test_sandbox_fleet import make

    fleet, machine, served, clock = make(tmp_path)
    clock.now = NOW
    served[ADDRESS] = capacity_report(machine, at=NOW, free=free,
                                      resources={**RESOURCES, "sessions": [f"s-{n}" for n in range(listed)]})
    asyncio.run(fleet.poll_once())
    assert fleet.reported_load((MACHINE,)) == load
    assert fleet.reported_load(("other",)) == 0


def test_the_issuer_and_the_yield_ledger_read_one_set_of_capacity_refusals():
    from reliquary.sandbox import capacity_refusals, rl_yield, sessions

    assert sessions.CAPACITY_REFUSALS is rl_yield.CAPACITY_REASONS is capacity_refusals.CAPACITY_REFUSALS
    assert "open_queue_key_full" not in capacity_refusals.CAPACITY_REFUSALS
