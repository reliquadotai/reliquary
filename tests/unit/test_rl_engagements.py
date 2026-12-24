"""RL sandbox sessions bound to an episode precommit."""
import asyncio
from types import SimpleNamespace

import pytest

attest = pytest.importorskip("reliquary_sandbox.attest")

from reliquary.protocol.service_episode import rl_engagement  # noqa: E402
from reliquary.sandbox.rl_engagements import EpisodeEnvironmentView  # noqa: E402
from reliquary.sandbox.sessions import ABORTED, CLOSED, VOIDED, SandboxPolicy, SessionBook
from reliquary.sandbox.tasks import ResolvedTask  # noqa: E402
from tests.unit.episode_v2_fixtures import ENV_PACKAGE, EPISODE, TASK, episode_contract  # noqa: E402
from tests.unit.sandbox_fixtures import IMAGE, MACHINE, NOW, transcript  # noqa: E402

HOTKEY = "5Hot"
CONTRACT = episode_contract()
POLICY = CONTRACT.episode_policy(EPISODE)


def engagement(precommit, seed):
    return {"kind": "rl_precommit", "precommit": {"precommit_sha256": precommit.sha256, "seed_index": seed}}


def open_(env, seed, *, request_id=None, hotkey=HOTKEY, precommit=None):
    return asyncio.run(env.issuer.open(hotkey=hotkey, request_id=request_id or f"{seed:032x}",
                                       engagement=engagement(precommit or env.precommit, seed)))


def close(env, grant, status=None, reason="final"):
    session = attest.SessionClaims.from_dict(grant.token["claims"])
    signed = None if reason == "open_failed" else transcript(env.validator, env.machine, session,
                                                             status=status, env_package=ENV_PACKAGE)
    return asyncio.run(env.issuer.close(hotkey=HOTKEY, session_id=grant.session_id, reason=reason,
                                        transcript=signed))


def test_the_corpus_stub_is_untouched():
    from reliquary.sandbox.sessions import RlPrecommitEngagements

    refused = asyncio.run(RlPrecommitEngagements().terms(HOTKEY, {"kind": "rl_precommit"}))
    assert refused.reason == "engagement_kind_unsupported"


def test_a_signed_open_refusal_frees_a_lease_rollout_only():
    from reliquary.protocol.service_episode import rl_lease_engagement
    from reliquary.sandbox.sessions import CLOSED, SandboxPolicy, SessionBook, SessionRecord

    def record(n, engagement, fault):
        return SessionRecord(session_id=f"s{n}", hotkey=HOTKEY, request_id=f"r{n}", engagement_sha256="0" * 64,
                             kind="rl_lease", engagement=engagement, env="e", split="rl", index=0, checkpoint="k0",
                             job_id=None, prompt_index=None, machine_id=MACHINE, issued_at=NOW, expires_at=NOW + 60,
                             token_sha256=f"{n:064d}", state=CLOSED, closed_status="open_failed", fault=fault)

    book = SessionBook(SandboxPolicy())
    lease = rl_lease_engagement("a" * 32, 3)
    for n in range(3):                                  # a full machine, again and again: never the miner's
        book.add(record(n, lease, "open_refused:no_capacity"))
    assert not book.engagement_held(lease)
    book.add(record(9, lease, None))                    # a failed open without a verified receipt keeps it
    assert book.engagement_held(lease)
    other = rl_engagement(1, "b" * 64, 0)               # the window path keeps its rule
    book.add(record(10, other, "open_refused:no_capacity"))
    assert book.engagement_held(other)


def test_a_lease_is_failed_by_the_sandbox_only_on_its_rollouts_last_verified_sessions():
    from reliquary.protocol.service_episode import rl_lease_engagement
    from reliquary.sandbox.rl_engagements import lease_sandbox_failure
    from reliquary.sandbox.sessions import CLOSED_GRADED, LIVE, SessionRecord

    def record(n, index, state, status=None, *, lease_id="a" * 32, hotkey=HOTKEY, at=NOW, fault=None, ended=None):
        return SessionRecord(session_id=f"s{n}", hotkey=hotkey, request_id=f"r{n}", engagement_sha256="0" * 64,
                             kind="rl_lease", engagement=rl_lease_engagement(lease_id, index), env="e", split="rl",
                             index=0, checkpoint="k0", job_id=None, prompt_index=None, machine_id=MACHINE,
                             issued_at=at, expires_at=at + 60, token_sha256=f"{n:064d}", state=state,
                             closed_status=status, fault=fault, ended_status=ended)

    lease = SimpleNamespace(lease_id="a" * 32, hotkey=HOTKEY)
    book = SessionBook(SandboxPolicy())
    book.add(record(0, 0, CLOSED_GRADED, "graded", ended="graded"))
    book.add(record(1, 1, LIVE))
    book.add(record(2, 2, CLOSED, "expired", ended="expired"))       # the agent ran out of time: its own doing
    book.add(record(3, 3, CLOSED, "open_failed"))                     # an unverified failed open: the miner's word
    book.add(record(4, 4, CLOSED, "box_failed", hotkey="5Other"))     # another hotkey's session never counts
    book.add(record(5, 5, CLOSED, "box_failed", lease_id="b" * 32))   # nor one of another lease
    assert lease_sandbox_failure(book, lease) is None
    book.add(record(6, 6, ABORTED, "aborted", ended="aborted"))
    book.add(record(7, 6, CLOSED_GRADED, "graded", at=NOW + 5))       # played again after the abort: judged by it
    assert lease_sandbox_failure(book, lease) is None
    book.add(record(8, 7, CLOSED, "box_failed", ended="box_failed"))   # its box died (OOM at its limit)
    cause, detail = lease_sandbox_failure(book, lease)
    assert cause == "box_failed" and "rollout 7" in detail and "s8" in detail
    for state, status, fault, expected in ((ABORTED, "aborted", None, "aborted"),
                                           (VOIDED, "machine_drained", None, "machine_drained"),
                                           (CLOSED, "open_failed", "open_refused:no_capacity", "open_refused"),
                                           (CLOSED, "open_failed", "validator_restarted", "validator_restarted")):
        one = SessionBook(SandboxPolicy())
        one.add(record(20, 9, state, status, fault=fault))
        assert lease_sandbox_failure(one, lease)[0] == expected


class _AdmissionFleet:
    def __init__(self, serving):
        self.calls, self._serving = [], serving

    def serving(self, env, package, **kw):
        self.calls.append(("serving", kw))
        return ["m"] if self._serving else []

    def servable(self, **kw):
        self.calls.append(("servable", kw))
        return 9


@pytest.mark.parametrize("tools,claim", [(("functions",), "reliquary-tools/3"), (None, None)])
def test_admission_asks_the_fleet_for_the_sessions_tools_version(tools, claim):
    import dataclasses

    from reliquary.validator.rl_sandbox_wiring import placement_refusal

    policy = POLICY if tools is None else dataclasses.replace(POLICY, tools=tools)

    async def resolve(index):
        return ResolvedTask(IMAGE, {})

    view = EpisodeEnvironmentView(policy=policy, resolve_task=resolve)

    def run(fleet):
        return asyncio.run(placement_refusal(fleet=fleet, view=view, session_policy=SandboxPolicy(),
                                             environment=EPISODE, task_index=TASK, group=2, clock=lambda: NOW))

    fleet = _AdmissionFleet(serving=True)
    assert run(fleet) is None
    for _, kw in fleet.calls:
        assert kw.get("tools_version") == claim and ("tools_version" in kw) is (claim is not None)
    # no machine advertises /3 yet: retryable, never a final refusal of the task
    assert run(_AdmissionFleet(serving=False))[0] == "fleet_unavailable"
