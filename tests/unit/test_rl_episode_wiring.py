"""The RL validator's sandbox side."""
import asyncio
import dataclasses
import json
import re
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

attest = pytest.importorskip("reliquary_sandbox.attest")

from reliquary.infrastructure import sandbox_store  # noqa: E402
from reliquary.infrastructure.sandbox_store import MemorySessionStore  # noqa: E402
from reliquary.sandbox import rl_engagements  # noqa: E402
from reliquary.sandbox.routes import REFUSAL_STATUS  # noqa: E402
from reliquary.sandbox.sessions import (  # noqa: E402
    HANDED_BACK, SUBMITTED, SandboxPolicy, SessionBook,
)
from reliquary.validator.rl_sandbox_wiring import RL_PREFIX  # noqa: E402
from tests.unit.test_trajectory_parse import EOT, TERM  # noqa: E402

PATHS = {f"{RL_PREFIX}/sandbox/sessions", f"{RL_PREFIX}/sandbox/sessions/{{session_id}}/close",
         f"{RL_PREFIX}/episodes/precommit"}
VALIDATOR_SS58 = "5FHneW46xGXgs5mUiveU4sbTyGBzmstUspZC92UhjJM694ty"     # //Bob
STOPS = {TERM, EOT}


def _paths(app) -> set[str]:
    return set(app.openapi()["paths"])


def test_every_rl_engagement_refusal_has_an_explicit_status():
    """Items 10-11: the RL book's refusals are mapped, never the UNMAPPED fallback."""
    source = Path(rl_engagements.__file__).read_text()
    emitted = set(re.findall(r'Refusal\(\s*"([a-z_]+)"', source))
    assert {"precommit_unknown", "precommit_stale", "seed_out_of_pool", "environment_not_served",
            "session_too_long"} <= emitted
    assert emitted <= set(REFUSAL_STATUS), emitted - set(REFUSAL_STATUS)
    assert {r: REFUSAL_STATUS[r] for r in ("precommit_unknown", "precommit_stale", "seed_out_of_pool",
                                           "session_too_long", "environment_not_served")} == {
        "precommit_unknown": 409, "precommit_stale": 409, "seed_out_of_pool": 409, "session_too_long": 409,
        "environment_not_served": 503}


# --- the validation service ---


# --- a stalled window opens no session ---


# --- the precommit route is bounded before its signature check ---
ALICE = "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY"
CHARLIE = "5FLSigC9HGRKVhB9FiEo4Y3koPsNmBmLJbpXg2mp1hXcS59Y"
DAVE = "5DAAnrj7VHTznn2AWBemMuyBwZWs6FNFjdyVXUeYum3PTXFy"


class _Body:
    """A request whose body arrives when ``gate`` is set (at once without one)."""

    headers = {}

    def __init__(self, raw, gate=None):
        self.raw, self.gate = raw, gate

    async def stream(self):
        if self.gate is not None:
            await self.gate.wait()
        yield self.raw


# --- M2: the RL open route is bounded like the precommit route ---


async def test_the_open_route_bounds_the_opens_it_verifies_at_once_but_not_their_bodies():
    from reliquary.sandbox.routes import build_sandbox_sessions_router
    from reliquary.validator.corpus_registration import NOT_REGISTERED

    held = asyncio.Event()

    async def registration(hotkey):
        await held.wait()
        return NOT_REGISTERED

    router = build_sandbox_sessions_router(
        SimpleNamespace(), policy=SandboxPolicy(), validator_hotkey=VALIDATOR_SS58, prefix=RL_PREFIX,
        verify_open=lambda *a, **k: True, registration=registration, max_preauth_opens=1,
        open_body_timeout_s=5.0)
    endpoint = next(route.endpoint for route in router.routes if route.path == f"{RL_PREFIX}/sandbox/sessions")
    raw = json.dumps({"miner_hotkey": ALICE, "at": int(time.time()), "request_id": "a" * 32,
                      "engagement": {"kind": "rl_precommit", "precommit": {"seed_index": 0}},
                      "signature": "00"}).encode()
    arrive = asyncio.Event()
    slow = asyncio.ensure_future(endpoint(_Body(raw, arrive)))           # a slow body holds no slot
    await asyncio.sleep(0.05)
    first = asyncio.ensure_future(endpoint(_Body(raw)))                    # held in its slot
    await asyncio.sleep(0.05)
    busy = await asyncio.wait_for(endpoint(_Body(raw)), 5)
    assert busy.status_code == 503 and json.loads(busy.body)["reason"] == "open_busy", json.loads(busy.body)
    held.set()
    assert (await asyncio.wait_for(first, 5)).status_code == 403
    arrive.set()
    assert (await asyncio.wait_for(slow, 5)).status_code == 403


# --- precommit rows retention ---
def _settle(rt, window):
    with rt._txn():
        rt.db.execute("INSERT INTO service_settled VALUES(?,?,?,?)", (rt.contract.sha256, window, 0, "{}"))


# --- the hand-back hook ---
def _record(session_id, *, sha, hotkey="5Hot", state=SUBMITTED, seed=0, expires_at=None, issued_at=None):
    from reliquary.protocol.service_episode import rl_engagement
    from reliquary.sandbox.sessions import SessionRecord

    now = int(time.time())
    return SessionRecord(
        session_id=session_id, hotkey=hotkey, request_id=f"r-{session_id}", engagement_sha256="e" * 64,
        kind="rl_precommit", engagement=rl_engagement(1, sha, seed), env="reliquary-swe", split="train:rl",
        index=3, checkpoint="d" * 40, job_id=None, prompt_index=None, machine_id="m",
        issued_at=issued_at or now - 60, expires_at=expires_at or now + 600, token_sha256="t" * 64, state=state,
        closed_status="graded" if state == SUBMITTED else None, closed_at=now - 30 if state == SUBMITTED else None)


class Outcomes:
    def __init__(self):
        self.calls = []

    def group_settled(self, **kwargs):
        self.calls.append(("settled", kwargs))

    def group_handed_back(self, **kwargs):
        self.calls.append(("handed_back", kwargs))


def test_a_handed_back_session_still_counts_against_the_miners_open_rate():
    """M1: a hand-back gives no opens back (the sessions were opened; only the yield/quota excludes them)."""
    book = SessionBook(SandboxPolicy(max_opens_per_hour=2))
    now = int(time.time())
    for n in range(2):
        book.add(_record(f"s-{n}", sha="c" * 64, seed=n, issued_at=now - 60))
    assert book.open_refusal("5Hot", now).reason == "open_rate_cap"
    for n in range(2):
        book.get(f"s-{n}").closed_status = HANDED_BACK
    assert book.open_refusal("5Hot", now).reason == "open_rate_cap"


async def test_the_store_takes_a_hand_back_and_nothing_else_on_a_submitted_record():
    store = MemorySessionStore()
    record = _record("s-1", sha="c" * 64)
    await store.create(record.to_document())
    handed = dataclasses.replace(record, closed_status=HANDED_BACK, closed_at=record.closed_at + 5)
    await store.update(handed.to_document())
    assert store.documents["s-1"]["closed_status"] == HANDED_BACK
    with pytest.raises(sandbox_store.SessionStoreConflict):
        await store.update(dataclasses.replace(record, closed_status="whatever").to_document())
    with pytest.raises(sandbox_store.SessionStoreConflict):                 # nothing else may change with it
        await store.update(dataclasses.replace(handed, machine_id="other").to_document())


def test_a_v2_order_without_episode_envs_never_loads_the_sandbox_package(tmp_path):
    """M3: a validator with no signed-episode env never imports reliquary_sandbox."""
    import subprocess
    import sys

    script = (
        "import asyncio, sys, pathlib\n"
        "import pytest\n"
        "from tests.unit.test_service_window_build import _open, _service\n"
        "assert 'reliquary_sandbox' not in sys.modules\n"
        "mp = pytest.MonkeyPatch()\n"
        # The subprocess escapes tests/unit/conftest.py: offer whole splits here too, so the
        # test never depends on the length of the locally installed datasets.
        "mp.setattr('reliquary.protocol.rl_prompt_ranges.RL_PROMPT_RANGES', {})\n"
        "svc = _service(mp, pathlib.Path(sys.argv[1]))\n"
        "assert not svc._service_runtime.contract.episode_environments\n"
        "async def main():\n"
        "    await svc._start_episode_services()\n"
        "    await _open(svc)\n"
        "asyncio.run(main())\n"
        "assert getattr(svc, '_episode_services', None) is None\n"
        "print('LOADED' if 'reliquary_sandbox' in sys.modules else 'CLEAN')\n")
    root = Path(__file__).resolve().parents[2]
    done = subprocess.run([sys.executable, "-c", script, str(tmp_path)], cwd=root, capture_output=True,
                          text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip().splitlines()[-1] == "CLEAN"


# --- nothing published carries a transcript ---
