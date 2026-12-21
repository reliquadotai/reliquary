"""The orchestrator's sessions: its own caps (live, per order), none of the miners' per-hotkey limits."""
import asyncio
from types import SimpleNamespace

import pytest

attest = pytest.importorskip("reliquary_sandbox.attest")

from reliquary.infrastructure.sandbox_store import MemorySessionStore  # noqa: E402
from reliquary.sandbox.sessions import (  # noqa: E402
    ABORTED, CLOSED, LIVE, ORCHESTRATOR_KIND, SUBMITTED, Grant, OrchestratorEngagements, OrchestratorSessions,
    Refusal, SandboxPolicy, SessionBook, SessionIssuer, SignedJobView,
)
from reliquary.sandbox.tasks import ResolvedTask  # noqa: E402
from tests.unit.sandbox_fixtures import IMAGE, directory, signer, transcript  # noqa: E402
from tests.unit.test_sandbox_sessions import JOB, Clock, FakeFleet  # noqa: E402

KEY = "5Orchestrator"


def test_the_orchestrator_policy_reads_its_caps_and_lifts_the_rates():
    default = SandboxPolicy.orchestrator({}, base=SandboxPolicy())
    assert (default.max_live_per_hotkey, default.max_live_per_hotkey_job) == (96, 32)
    assert not default.one_session_per_prompt
    assert min(default.max_opens_per_hour, default.max_aborted_per_day,
               default.max_refused_opens_per_minute) >= 1 << 30
    env = {"RELIQUARY_ORCHESTRATOR_MAX_LIVE": "7", "RELIQUARY_ORCHESTRATOR_MAX_PER_ORDER": "3",
           "RELIQUARY_SANDBOX_OPEN_WINDOW_S": "200"}
    read = SandboxPolicy.orchestrator(env)
    assert (read.max_live_per_hotkey, read.max_live_per_hotkey_job, read.open_window_s) == (7, 3, 200)
    with pytest.raises(ValueError):
        SandboxPolicy.orchestrator({"RELIQUARY_ORCHESTRATOR_MAX_LIVE": "0"})


def _build(tmp_path, policy):
    validator, machine = signer(tmp_path, "v", "v1"), signer(tmp_path, "m", "k1")
    clock = Clock()

    async def resolve(index):
        return ResolvedTask(IMAGE, {}, None, None, None)

    views = {JOB.job_id: SignedJobView(job=JOB, resolve_task=resolve, slots_remaining=None)}
    ids = iter(f"s-{n}" for n in range(1000))
    book = SessionBook(policy)
    issuer = SessionIssuer(
        book=book, store=MemorySessionStore(), fleet=FakeFleet(directory(machine)), signer=validator,
        token_verifier=attest.Ed25519TokenVerifier({"v1": validator.public_key_b64}),
        engagements={ORCHESTRATOR_KIND: OrchestratorEngagements(views.get, policy)},
        policy=policy, clock=clock, new_session_id=lambda: next(ids))
    sessions = OrchestratorSessions(issuer, KEY, views, clock=clock)
    return SimpleNamespace(sessions=sessions, issuer=issuer, validator=validator, machine=machine, clock=clock)


def _final(env, grant, status):
    return transcript(env.validator, env.machine, attest.SessionClaims.from_dict(grant.token["claims"]),
                      status=status)


def test_orchestrator_policy_ignores_miner_limits(tmp_path):
    # a base whose miner limits would bind at once: 1 open an hour, 1 abort a day, one session per prompt
    base = SandboxPolicy(max_opens_per_hour=1, max_aborted_per_day=1, max_live_per_hotkey_job=1)
    policy = SandboxPolicy.orchestrator({"RELIQUARY_ORCHESTRATOR_MAX_LIVE": "5",
                                         "RELIQUARY_ORCHESTRATOR_MAX_PER_ORDER": "3"}, base=base)
    env = _build(tmp_path, policy)
    s = env.sessions

    def open_(episode, prompt=3):
        return asyncio.run(s.open(JOB.job_id, prompt, episode))

    first = open_("e0")
    assert isinstance(first, Grant), first
    assert first.token["claims"]["hotkey"] == KEY
    assert first.token["claims"]["engagement"] == f"corpus:{JOB.job_id}:3"    # the row, as the intake reads it
    aborted = asyncio.run(s.close(first.session_id, _final(env, first, "aborted"), kept=False))
    assert aborted == ABORTED
    # the same prompt three times at once, after an abort, past one open an hour
    grants = [open_(f"e{k}") for k in (1, 2, 3)]
    assert all(isinstance(g, Grant) for g in grants), grants
    assert s.live() == s.live(JOB.job_id) == 3 and s.free() == 2
    capped = open_("e4", prompt=4)
    assert isinstance(capped, Refusal) and capped.reason == "job_live_cap"      # the per-order cap
    # a played episode, kept: closed final then submitted, its cap freed
    assert asyncio.run(s.close(grants[0].session_id, _final(env, grants[0], "graded"), kept=True)) == SUBMITTED
    assert s.live() == 2
    # graded but not kept: withdrawn; no transcript: a failed open
    assert asyncio.run(s.close(grants[1].session_id, _final(env, grants[1], "graded"), kept=False)) == CLOSED
    assert asyncio.run(s.close(grants[2].session_id, None, kept=False)) == CLOSED
    assert s.live() == 0
    # the same episode id again is the same request (one session per episode)
    again = open_("e5")
    assert asyncio.run(s.open(JOB.job_id, 3, "e5")).session_id == again.session_id


def test_the_total_cap_holds_across_orders(tmp_path):
    policy = SandboxPolicy.orchestrator({"RELIQUARY_ORCHESTRATOR_MAX_LIVE": "2"}, base=SandboxPolicy())
    env = _build(tmp_path, policy)
    for k in range(2):
        assert isinstance(asyncio.run(env.sessions.open(JOB.job_id, 3, f"e{k}")), Grant)
    refused = asyncio.run(env.sessions.open(JOB.job_id, 3, "e9"))
    assert isinstance(refused, Refusal) and refused.reason == "live_cap"
    assert env.sessions.free() == 0


def test_sessions_left_live_by_a_restart_are_released(tmp_path):
    policy = SandboxPolicy.orchestrator({}, base=SandboxPolicy())
    env = _build(tmp_path, policy)
    grant = asyncio.run(env.sessions.open(JOB.job_id, 3, "e0"))
    assert env.issuer.book.get(grant.session_id).state == LIVE
    assert asyncio.run(env.sessions.release_restored()) == 1
    assert env.issuer.book.get(grant.session_id).state == CLOSED and env.sessions.live() == 0
