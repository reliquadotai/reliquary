"""Who may open a sandbox episode: the engagement, the reservation, the per-hotkey
caps, the machine; and how each session ends."""

import asyncio
import dataclasses
from types import SimpleNamespace

import pytest

attest = pytest.importorskip("reliquary_sandbox.attest")

from reliquary.corpus.job import parse_job  # noqa: E402
from reliquary.infrastructure import sandbox_store  # noqa: E402
from reliquary.infrastructure.sandbox_store import MemorySessionStore, R2SessionStore  # noqa: E402
from reliquary.sandbox.fleet import Placement  # noqa: E402
from reliquary.sandbox import sessions  # noqa: E402
from reliquary.sandbox.sessions import (  # noqa: E402
    ABORTED, CLOSED, CLOSED_GRADED, LAPSED, LIVE, SUBMITTED, VOIDED, SessionRecord, CorpusEngagements, Grant,
    RlPrecommitEngagements, SandboxPolicy, SessionBook, SessionIssuer, SignedJobView,
)
from reliquary.sandbox.tasks import ResolvedTask  # noqa: E402
from tests.unit.sandbox_fixtures import (  # noqa: E402
    ADDRESS, IMAGE, MACHINE, NOW, directory, signer, transcript,
)
from tests.unit.test_corpus_job_episode import _manifest  # noqa: E402
from tests.unit.test_corpus_job_signed_sandbox import signed_episode  # noqa: E402
from tests.unit.test_corpus_job_store import _FakeMultiObjectR2  # noqa: E402

JOB = parse_job(_manifest(episode=signed_episode()))
CORPUS = {"kind": "corpus", "job_id": JOB.job_id, "prompt_index": 3}


@pytest.fixture(autouse=True)
def _sessions_logs_reach_caplog():
    """Importing bittensor sets every logger that exists then to CRITICAL; without this,
    a log assertion here would pass on an empty capture."""
    logger = sessions.logger
    level = logger.level
    logger.setLevel("DEBUG")
    yield
    logger.setLevel(level)


class FakeFleet:
    def __init__(self, snapshot, placement=Placement(MACHINE, ADDRESS)):
        self.snapshot, self.placement = snapshot, placement
        self.picked, self.issued = [], []
        self.issued_kw, self.settled = [], []
        self.ready = True
        self.placeable = True
        self.machines = (MACHINE,)

    def could_place(self, **kw):
        return None if not self.ready else self.placeable

    def servable_machines(self, **kw):
        return self.machines

    def directory_ready(self, now=None):
        return self.ready

    def pick(self, **kw):
        self.picked.append(kw)
        return self.placement

    def note_issued(self, machine_id, at, **kw):
        self.issued.append((machine_id, at))
        self.issued_kw.append(kw)

    def note_settled(self, session_id):
        self.settled.append(session_id)

    def directory(self):
        return self.snapshot


class Clock:
    def __init__(self):
        self.now = NOW

    def __call__(self):
        return self.now


def build(tmp_path, *, remaining=2, policy=SandboxPolicy(), store=None, limits=None, clock=None,
          jobs=None, options_sha256=None, prepare_timeout_s=None, cpu_millis=None, job=None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    validator, machine = signer(tmp_path, "v", "v1"), signer(tmp_path, "m", "k1")
    clock = clock or Clock()
    book = SessionBook(policy)
    store = store if store is not None else MemorySessionStore()
    fleet = FakeFleet(directory(machine))
    left = {"n": remaining}

    async def resolve(index):
        return ResolvedTask(IMAGE, dict(limits or {}), options_sha256, prepare_timeout_s, cpu_millis)

    async def slots(index):
        return left["n"]

    job = job or JOB
    view = SignedJobView(job=job, resolve_task=resolve, slots_remaining=slots)
    jobs = jobs if jobs is not None else {job.job_id: view}
    ids = iter(f"s-{n}" for n in range(1000))
    issuer = SessionIssuer(
        book=book, store=store, fleet=fleet, signer=validator,
        token_verifier=attest.Ed25519TokenVerifier({"v1": validator.public_key_b64}),
        engagements={"corpus": CorpusEngagements(jobs.get, book, clock),
                     "rl_precommit": RlPrecommitEngagements()},
        policy=policy, clock=clock, new_session_id=lambda: next(ids))
    return SimpleNamespace(issuer=issuer, book=book, store=store, fleet=fleet, validator=validator,
                           machine=machine, clock=clock, left=left)


def open_(env, hotkey="5Hot", request_id="a" * 32, engagement=CORPUS):
    return asyncio.run(env.issuer.open(hotkey=hotkey, request_id=request_id, engagement=engagement))


def final_of(env, grant, status, **kw):
    session = attest.SessionClaims.from_dict(grant.token["claims"])
    return transcript(env.validator, env.machine, session, status=status, **kw)


def close(env, grant, transcript_, hotkey="5Hot", reason="final"):
    return asyncio.run(env.issuer.close(hotkey=hotkey, session_id=grant.session_id, reason=reason,
                                        transcript=transcript_))


def test_a_grant_binds_the_engagement_and_raises_budgets_to_the_tasks_limits(tmp_path):
    env = build(tmp_path, limits={"memory_bytes": 6 * 1024**3, "cpus": 4})
    grant = open_(env)
    claims = attest.verify_session_token(grant.token, {"v1": attest.public_key_from_b64(
        env.validator.public_key_b64)})
    assert (claims.hotkey, claims.engagement, claims.env, claims.split, claims.index,
            claims.checkpoint, claims.machine_id, claims.image) == (
        "5Hot", f"corpus:{JOB.job_id}:3", "reliquary-swe", "train", 3, JOB.checkpoint_sha256,
        MACHINE, IMAGE)
    assert claims.budgets.memory_bytes == 6 * 1024**3
    assert claims.expires_at == NOW + 900 + JOB.episode.sandbox.budgets.wall_s
    assert grant.gateway_url == ADDRESS and env.fleet.issued == [(MACHINE, NOW)]


def _budgets(env):
    return attest.verify_session_token(open_(env).token, {"v1": attest.public_key_from_b64(
        env.validator.public_key_b64)}).budgets


def test_a_customer_tasks_cpu_budget_is_its_wall_time_on_every_cpu_it_declares(tmp_path):
    """A Harbor task's 2.5 h on 2 CPUs is 5 CPU hours: under the job's CPU budget its run would close on CPU (infra,
    redone) long before its own time limit."""
    customer = dataclasses.replace(JOB, episode=dataclasses.replace(JOB.episode, customer={
        "env_id": "customer:acct/fix@" + "a" * 64, "tasks_sha256": "a" * 64, "image": None}))
    budgets = _budgets(build(tmp_path, limits={"wall_s": 9000}, cpu_millis=2000, job=customer))
    assert (budgets.wall_s, budgets.cpu_s) == (9000, 18000)
    half = _budgets(build(tmp_path / "half", limits={"wall_s": 1001}, cpu_millis=1500, job=customer))
    assert half.cpu_s == max(JOB.episode.sandbox.budgets.cpu_s, -(-half.wall_s * 1500 // 1000))  # rounded up


def test_a_customer_tasks_memory_budget_has_a_margin(tmp_path):
    """2026-12-14: a customer box sized to exactly its memory budget failed room_oom with an idle agent (the room's own
    system and the env's services take their share): its budget gets a quarter more, at least 512 MiB, at most the
    gateways' 16 GiB."""
    from reliquary.sandbox.sessions import CUSTOMER_MEMORY_CEILING

    customer = dataclasses.replace(JOB, episode=dataclasses.replace(JOB.episode, customer={
        "env_id": "customer:acct/fix@" + "a" * 64, "tasks_sha256": "a" * 64, "image": None}))
    declared = _budgets(build(tmp_path, limits={"memory_bytes": 8 * 1024**3}, job=customer))
    assert declared.memory_bytes == 10 * 1024**3
    base = JOB.episode.sandbox.budgets.memory_bytes
    default = _budgets(build(tmp_path / "default", job=customer))
    assert default.memory_bytes == min(CUSTOMER_MEMORY_CEILING, base + max(512 * 1024**2, base // 4))
    big = _budgets(build(tmp_path / "big", limits={"memory_bytes": 15 * 1024**3}, job=customer))
    assert big.memory_bytes == CUSTOMER_MEMORY_CEILING == 16 * 1024**3


def test_a_bridged_envs_memory_budget_has_no_margin(tmp_path):
    budgets = _budgets(build(tmp_path, limits={"memory_bytes": 8 * 1024**3}))
    assert budgets.memory_bytes == max(JOB.episode.sandbox.budgets.memory_bytes, 8 * 1024**3)


def test_a_bridged_envs_cpu_budget_stays_the_jobs(tmp_path):
    """Only customer versions: a bridged env's gateways cap CPU time at their own figure."""
    budgets = _budgets(build(tmp_path, limits={"wall_s": 9000}, cpu_millis=2000))
    assert budgets.cpu_s == JOB.episode.sandbox.budgets.cpu_s


def test_the_options_the_task_was_resolved_with_go_to_placement(tmp_path):
    env = build(tmp_path, options_sha256="1" * 64)
    open_(env)
    assert env.fleet.picked[-1]["env_options_sha256"] == "1" * 64
    env = build(tmp_path / "none")
    open_(env)
    assert env.fleet.picked[-1]["env_options_sha256"] is None


@pytest.mark.parametrize("prepare_timeout_s,open_window_s", [
    (None, 900), (30, 900), (1800.25, 1921),
])
def test_a_corpus_token_covers_declared_preparation_and_the_full_episode(
        tmp_path, prepare_timeout_s, open_window_s):
    env = build(tmp_path, prepare_timeout_s=prepare_timeout_s)
    grant = open_(env)
    claims = attest.verify_session_token(grant.token, {"v1": attest.public_key_from_b64(
        env.validator.public_key_b64)})
    expected_validity = open_window_s + JOB.episode.sandbox.budgets.wall_s
    assert claims.expires_at == NOW + expected_validity
    assert env.fleet.picked[-1]["validity_s"] == expected_validity


def test_the_default_resolver_carries_the_bridged_env_options_digest(monkeypatch):
    from reliquary.environment import bridged_swe
    from reliquary.sandbox.tasks import SweTaskResolver

    task = SimpleNamespace(image=IMAGE, limits=None)
    monkeypatch.setattr(bridged_swe, "sandbox_task_of", lambda split, index: task)
    resolved = asyncio.run(SweTaskResolver("train").resolve(0))
    loading = pytest.importorskip("reliquary_sandbox_verifiers.loading")
    assert resolved.env_options_sha256 == loading.options_sha256(bridged_swe.GATEWAY_OPTIONS)
    injected = SweTaskResolver("train", sandbox_task=lambda split, index: task)
    assert asyncio.run(injected.resolve(0)).env_options_sha256 is None


def test_a_resent_request_gets_the_same_token_once(tmp_path):
    env = build(tmp_path)
    first, again = open_(env), open_(env)
    assert again == first and len(env.fleet.issued) == 1
    assert env.book.reserved(JOB.job_id, 3, NOW) == 1


def test_a_token_never_reaches_the_logs(tmp_path, caplog):
    env = build(tmp_path)
    caplog.set_level("DEBUG")
    grant = open_(env)
    assert f"sandbox session {grant.session_id} issued" in caplog.text   # captured for real
    assert grant.token["signature"] not in caplog.text
    assert grant.token["signature"] not in repr(grant)
    assert "signature" not in env.store.documents[grant.session_id]


def test_a_prompt_has_as_many_reservations_as_free_slots(tmp_path):
    env = build(tmp_path, remaining=1)
    grant = open_(env)
    refused = open_(env, hotkey="5Other", request_id="b" * 32)
    assert refused.reason == "prompt_unavailable"
    close(env, grant, final_of(env, grant, "expired"))
    assert isinstance(open_(env, hotkey="5Other", request_id="b" * 32), Grant)


@pytest.mark.parametrize("engagement,reason", [
    ({"kind": "corpus", "job_id": "other", "prompt_index": 3}, "job_not_served"),
    ({"kind": "corpus", "job_id": JOB.job_id, "prompt_index": 10**9}, "prompt_mismatch"),
    ({"kind": "corpus", "job_id": JOB.job_id, "prompt_index": True}, "prompt_mismatch"),
    ({"kind": "rl_precommit", "precommit": {"window": 1}}, "engagement_kind_unsupported"),
    ({"kind": "batch"}, "engagement_kind_unsupported"),
])
def test_an_engagement_this_validator_cannot_serve_is_refused(tmp_path, engagement, reason):
    assert open_(build(tmp_path), engagement=engagement).reason == reason


def test_a_replay_job_gets_no_session(tmp_path):
    replay = parse_job(_manifest())
    view = SignedJobView(job=replay, resolve_task=None, slots_remaining=None)
    assert open_(build(tmp_path, jobs={JOB.job_id: view})).reason == "job_not_signed"


def test_a_complete_job_gets_no_session(tmp_path):
    env = build(tmp_path)
    env.left["n"] = None
    assert open_(env).reason == "job_complete"


def test_no_machine_means_retry_after(tmp_path):
    env = build(tmp_path)
    env.fleet.placement = None
    refused = open_(env)
    assert refused.reason == "sandbox_capacity" and refused.retry_after == 10
    assert env.book.reserved(JOB.job_id, 3, NOW) == 0


def test_a_store_failure_issues_nothing(tmp_path):
    env = build(tmp_path)
    env.store.fail = True
    refused = open_(env)
    assert refused.reason == "store_unavailable" and env.book.reserved(JOB.job_id, 3, NOW) == 0


def test_live_sessions_per_hotkey_are_capped(tmp_path):
    env = build(tmp_path, policy=SandboxPolicy(max_live_per_hotkey=1), remaining=5)
    open_(env)
    assert open_(env, request_id="b" * 32).reason == "live_cap"


def test_opens_per_hour_are_capped_and_aborted_ones_refunded(tmp_path):
    env = build(tmp_path, policy=SandboxPolicy(max_opens_per_hour=1), remaining=5)
    grant = open_(env)
    close(env, grant, final_of(env, grant, "aborted"))
    second = open_(env, request_id="b" * 32)
    assert isinstance(second, Grant)
    close(env, second, final_of(env, second, "box_failed"))
    assert open_(env, request_id="c" * 32).reason == "open_rate_cap"
    env.clock.now = NOW + 3601
    assert isinstance(open_(env, request_id="d" * 32), Grant)


def test_aborted_episodes_per_hotkey_are_capped(tmp_path):
    env = build(tmp_path, policy=SandboxPolicy(max_aborted_per_day=1), remaining=5)
    grant = open_(env)
    assert close(env, grant, final_of(env, grant, "aborted"))["state"] == ABORTED
    assert open_(env, request_id="b" * 32).reason == "aborted_cap"


@pytest.mark.parametrize("status,reason,state", [
    ("expired", None, CLOSED), ("box_failed", None, CLOSED),
    ("budget_exhausted", "transcript_bytes", CLOSED), ("aborted", "task changed", ABORTED),
])
def test_an_unpaid_final_ends_the_reservation(tmp_path, status, reason, state):
    env = build(tmp_path)
    grant = open_(env)
    closed = close(env, grant, final_of(env, grant, status, reason=reason))
    assert closed == {"session_id": grant.session_id, "state": state, "status": status}
    assert env.book.reserved(JOB.job_id, 3, NOW) == 0
    assert env.store.documents[grant.session_id]["state"] == state


@pytest.mark.parametrize("status,reason,state", [
    ("budget_exhausted", "max_calls", CLOSED_GRADED), ("budget_exhausted", "cpu_s", CLOSED),
    ("budget_exhausted", "transcript_bytes", CLOSED_GRADED),
    ("expired", "deadline passed", CLOSED), ("box_failed", None, CLOSED),
])
def test_a_profiles_model_budget_close_keeps_its_slot_to_be_submitted(tmp_path, monkeypatch, status, reason,
                                                                      state):
    from reliquary.corpus import job as job_module

    monkeypatch.setattr(job_module, "scores_model_closes", lambda episode: True)
    env = build(tmp_path)
    grant = open_(env)
    closed = close(env, grant, final_of(env, grant, status, reason=reason))
    assert closed["state"] == state
    # A model's close holds its slot like a graded episode; an infra end frees it to be redone.
    assert env.book.reserved(JOB.job_id, 3, NOW) == (1 if state == CLOSED_GRADED else 0)


def test_a_close_must_carry_the_sessions_own_verified_transcript(tmp_path):
    env = build(tmp_path, remaining=5)
    grant = open_(env)
    other = open_(env, request_id="b" * 32, engagement={**CORPUS, "prompt_index": 4})
    assert close(env, grant, final_of(env, other, "expired")).reason == "transcript_invalid"
    assert close(env, grant, None).reason == "transcript_invalid"
    assert close(env, grant, final_of(env, grant, "expired"), hotkey="5Other").reason == \
        "session_unknown"
    forged = final_of(env, grant, "expired")
    forged["records"][-1]["body"]["status"] = "aborted"
    assert close(env, grant, forged).reason == "transcript_invalid"


def test_a_failed_open_closes_without_a_transcript(tmp_path):
    env = build(tmp_path)
    grant = open_(env)
    assert close(env, grant, None, reason="open_failed")["state"] == CLOSED


def test_a_submitted_session_releases_its_reservation_once(tmp_path):
    env = build(tmp_path)
    grant = open_(env)
    asyncio.run(env.issuer.submitted(grant.session_id))
    asyncio.run(env.issuer.submitted(grant.session_id))
    assert env.book.get(grant.session_id).state == SUBMITTED
    assert env.book.reserved(JOB.job_id, 3, NOW) == 0
    assert grant.session_id in env.book.submitted_ids()


def test_a_session_past_its_grace_lapses(tmp_path):
    env = build(tmp_path)
    grant = open_(env)
    env.clock.now = grant.expires_at + attest.GRADING_GRACE_S + 1
    asyncio.run(env.issuer.maintain())
    assert env.book.get(grant.session_id).state == LAPSED
    assert env.book.reserved(JOB.job_id, 3, env.clock.now) == 0


def test_a_drained_machines_sessions_are_voided_without_fault(tmp_path):
    env = build(tmp_path)
    grant = open_(env)

    async def drain():
        env.issuer.void_machine(MACHINE)
        await asyncio.sleep(0)

    asyncio.run(drain())
    assert env.book.get(grant.session_id).state == VOIDED
    assert env.book.reserved(JOB.job_id, 3, NOW) == 0
    assert isinstance(open_(env, request_id="b" * 32), Grant)    # not an aborted re-roll


def test_a_restart_restores_reservations_and_caps_but_no_token(tmp_path, monkeypatch):
    fake = _FakeMultiObjectR2()
    monkeypatch.setattr(sandbox_store, "get_s3_client", lambda **kw: fake)
    policy = SandboxPolicy(max_live_per_hotkey=1)
    first = build(tmp_path / "a", store=R2SessionStore(), policy=policy, remaining=1)
    grant = open_(first)
    again = build(tmp_path / "b", store=R2SessionStore(), policy=policy, remaining=1)
    assert asyncio.run(again.issuer.restore()) == 1
    assert again.book.get(grant.session_id).state == LIVE
    assert again.book.reserved(JOB.job_id, 3, NOW) == 1
    assert open_(again).reason == "request_reused"                 # the token is not kept
    assert open_(again, request_id="b" * 32).reason == "live_cap"
    stored = fake.objects[sandbox_store.session_key(grant.session_id, grant.expires_at)]
    assert "signature" not in str(stored)


def test_the_policy_reads_the_environment():
    policy = SandboxPolicy.from_env({"RELIQUARY_SANDBOX_MAX_LIVE_PER_HOTKEY": "3",
                                     "RELIQUARY_SANDBOX_MAX_ABORTED_PER_DAY": "5"})
    assert (policy.max_live_per_hotkey, policy.max_aborted_per_day, policy.max_opens_per_hour) == \
        (3, 5, 120)
    with pytest.raises(ValueError):
        SandboxPolicy.from_env({"RELIQUARY_SANDBOX_MAX_LIVE_PER_HOTKEY": "0"})


def test_the_rl_stub_documents_its_mapping():
    stub = RlPrecommitEngagements()
    assert stub.kind == "rl_precommit" and "rl:{window}:{precommit_sha256}" in stub.__doc__
    refused = asyncio.run(stub.terms("5Hot", {"kind": "rl_precommit"}))
    assert refused.reason == "engagement_kind_unsupported"


def test_the_swe_task_resolver_reads_image_and_declared_limits():
    from reliquary.sandbox.tasks import SweTaskResolver

    seen = []

    def sandbox_task(split, index):
        seen.append((split, index))
        limits = SimpleNamespace(memory_bytes=4 * 1024**3, disk_bytes=None, pids=1024,
                                 wall_s=3600, per_call_timeout_s=600, max_calls=None)
        return SimpleNamespace(image=IMAGE, limits=limits)

    resolver = SweTaskResolver("train", sandbox_task=sandbox_task)
    task = asyncio.run(resolver.resolve(3))
    asyncio.run(resolver.resolve(3))
    assert task == ResolvedTask(IMAGE, {"memory_bytes": 4 * 1024**3, "pids": 1024,
                                        "wall_s": 3600, "per_call_timeout_s": 600})
    assert seen == [("train", 3)]


def test_a_stale_directory_refuses_an_open_retryably_before_any_placement(tmp_path):
    env = build(tmp_path)
    env.fleet.ready = False
    refused = open_(env)
    assert refused.reason == "directory_unavailable" and refused.retry_after == 10
    assert env.fleet.picked == [] and env.book.reserved(JOB.job_id, 3, NOW) == 0
    env.fleet.ready = True
    assert isinstance(open_(env), Grant)


def test_a_stale_directory_defers_a_close_instead_of_calling_it_unknown_key(tmp_path):
    env = build(tmp_path)
    grant = open_(env)
    env.fleet.ready = False
    refused = close(env, grant, final_of(env, grant, "expired"))
    assert refused.reason == "directory_unavailable" and refused.retry_after == 10
    assert env.book.get(grant.session_id).state == LIVE
    env.fleet.ready = True
    assert close(env, grant, final_of(env, grant, "expired"))["state"] == CLOSED


def test_a_refusal_never_echoes_the_token(tmp_path):
    env = build(tmp_path, remaining=5)
    grant = open_(env)
    forged = final_of(env, grant, "expired")
    forged["records"][-1]["body"]["status"] = "aborted"
    refused = close(env, grant, forged)
    assert grant.token["signature"] not in repr(refused)
    assert grant.token["signature"] not in str(env.store.documents)


def test_the_machine_is_asked_for_the_tokens_validity_and_budgets(tmp_path):
    env = build(tmp_path, limits={"memory_bytes": 6 * 1024**3})
    open_(env)
    (asked,) = env.fleet.picked
    budgets = JOB.episode.sandbox.budgets
    assert asked["validity_s"] == 900 + budgets.wall_s
    assert asked["budgets"] == {**budgets.to_contract(), "memory_bytes": 6 * 1024**3}
    assert (asked["image"], asked["env"], asked["env_package"], asked["now"]) == (
        IMAGE, "reliquary-swe", JOB.episode.sandbox.env_package, NOW)


def test_a_restart_keeps_the_aborted_cap(tmp_path, monkeypatch):
    fake = _FakeMultiObjectR2()
    monkeypatch.setattr(sandbox_store, "get_s3_client", lambda **kw: fake)
    policy = SandboxPolicy(max_aborted_per_day=1)
    first = build(tmp_path / "a", store=R2SessionStore(), policy=policy, remaining=5)
    grant = open_(first)
    assert close(first, grant, final_of(first, grant, "aborted"))["state"] == ABORTED
    again = build(tmp_path / "b", store=R2SessionStore(), policy=policy, remaining=5)
    assert asyncio.run(again.issuer.restore()) == 1
    assert again.book.get(grant.session_id).state == ABORTED
    assert open_(again, request_id="b" * 32).reason == "aborted_cap"



# -- one live session per prompt --------------------------------------------------

def test_a_hotkey_holds_one_live_session_per_prompt(tmp_path):
    env = build(tmp_path, remaining=5)
    open_(env)
    refused = open_(env, request_id="b" * 32)
    assert refused.reason == "prompt_live_cap"
    assert env.book.reserved(JOB.job_id, 3, NOW) == 1
    assert isinstance(open_(env, hotkey="5Other", request_id="b" * 32), Grant)


def test_a_hotkey_holds_a_bounded_number_of_live_sessions_per_job(tmp_path):
    env = build(tmp_path, policy=SandboxPolicy(max_live_per_hotkey_job=2), remaining=5)
    for n, index in enumerate((3, 4)):
        assert isinstance(open_(env, request_id=str(n) * 32,
                                engagement={**CORPUS, "prompt_index": index}), Grant)
    refused = open_(env, request_id="z" * 32, engagement={**CORPUS, "prompt_index": 5})
    assert refused.reason == "job_live_cap"
    assert SandboxPolicy().max_live_per_hotkey_job == 4
    assert SandboxPolicy.from_env({"RELIQUARY_SANDBOX_MAX_LIVE_PER_HOTKEY_JOB": "6"}) \
        .max_live_per_hotkey_job == 6


def test_a_graded_close_keeps_the_slot_until_submitted_or_lapsed(tmp_path):
    env = build(tmp_path, remaining=1)
    grant = open_(env)
    closed = close(env, grant, final_of(env, grant, "graded"))
    assert closed == {"session_id": grant.session_id, "state": CLOSED_GRADED, "status": "graded"}
    assert env.book.reserved(JOB.job_id, 3, NOW) == 1
    assert open_(env, hotkey="5Other", request_id="b" * 32).reason == "prompt_unavailable"
    asyncio.run(env.issuer.submitted(grant.session_id))
    assert env.book.get(grant.session_id).state == SUBMITTED
    assert env.store.documents[grant.session_id]["state"] == SUBMITTED
    assert env.book.reserved(JOB.job_id, 3, NOW) == 0


def test_a_graded_close_that_is_never_submitted_lapses(tmp_path):
    env = build(tmp_path)
    grant = open_(env)
    close(env, grant, final_of(env, grant, "graded"))
    env.clock.now = grant.expires_at + attest.GRADING_GRACE_S + 1
    asyncio.run(env.issuer.maintain())
    assert env.book.get(grant.session_id).state == LAPSED
    assert env.store.documents[grant.session_id]["state"] == LAPSED


def test_a_graded_close_is_not_voided_by_a_drain(tmp_path):
    env = build(tmp_path)
    grant = open_(env)
    close(env, grant, final_of(env, grant, "graded"))

    async def drain():
        env.issuer.void_machine(MACHINE)
        await asyncio.sleep(0)

    asyncio.run(drain())
    assert env.book.get(grant.session_id).state == CLOSED_GRADED


def test_a_submission_ends_a_graded_close(tmp_path):
    env = build(tmp_path)
    grant = open_(env)
    close(env, grant, final_of(env, grant, "graded"))
    asyncio.run(env.issuer.submitted(grant.session_id))
    assert env.book.get(grant.session_id).state == SUBMITTED
    assert env.store.documents[grant.session_id]["state"] == SUBMITTED
    assert env.book.reserved(JOB.job_id, 3, NOW) == 0


def test_a_lapsed_session_is_never_paid(tmp_path):
    env = build(tmp_path)
    grant = open_(env)
    env.clock.now = grant.expires_at + attest.GRADING_GRACE_S + 1
    asyncio.run(env.issuer.maintain())
    asyncio.run(env.issuer.submitted(grant.session_id))
    assert not sessions.session_submittable(LAPSED)
    assert env.book.get(grant.session_id).state == LAPSED
    assert env.store.documents[grant.session_id]["state"] == LAPSED
    # a lapsed session is paid only through an on-time claim
    assert asyncio.run(env.issuer.claim(grant.session_id, hotkey="5Hot")).reason == \
        "session_not_submittable"


def test_a_voided_session_is_never_paid(tmp_path):
    """A drained machine is our fault, so the miner keeps its open
    refund and opens again; its voided session's late graded submission is not paid."""
    env = build(tmp_path)
    grant = open_(env)

    async def drain_then_submit():
        env.issuer.void_machine(MACHINE)
        await asyncio.sleep(0)
        await env.issuer.submitted(grant.session_id)

    asyncio.run(drain_then_submit())
    assert not sessions.session_submittable(VOIDED)
    assert env.book.get(grant.session_id).state == VOIDED
    assert env.store.documents[grant.session_id]["state"] == VOIDED
    assert SUBMITTED not in sandbox_store.SESSION_TRANSITIONS[VOIDED]
    # the late close sees the voided state; the miner may open again
    assert close(env, grant, final_of(env, grant, "graded"))["state"] == VOIDED
    assert isinstance(open_(env, request_id="b" * 32), Grant)


def test_an_aborted_session_is_never_paid(tmp_path):
    env = build(tmp_path)
    grant = open_(env)
    assert close(env, grant, final_of(env, grant, "aborted"))["state"] == ABORTED
    asyncio.run(env.issuer.submitted(grant.session_id))
    assert not sessions.session_submittable(ABORTED)
    assert env.book.get(grant.session_id).state == ABORTED
    assert env.store.documents[grant.session_id]["state"] == ABORTED
    assert SUBMITTED not in sandbox_store.SESSION_TRANSITIONS[ABORTED]


def test_a_close_racing_a_submission_reports_the_submission(tmp_path, monkeypatch):
    env = build(tmp_path)
    grant = open_(env)
    real = sessions.verify_transcript

    def verify_while_submitted(*args, **kwargs):
        result = real(*args, **kwargs)
        env.book.settle(grant.session_id, SUBMITTED, now=NOW, status="graded")
        return result

    monkeypatch.setattr(sessions, "verify_transcript", verify_while_submitted)
    closed = close(env, grant, final_of(env, grant, "graded"))
    assert closed["state"] == SUBMITTED
    assert env.book.get(grant.session_id).state == SUBMITTED


def test_a_close_is_verified_outside_the_issuer_lock(tmp_path, monkeypatch):
    env = build(tmp_path)
    grant = open_(env)
    real = sessions.verify_transcript
    held = []

    def verify(*args, **kwargs):
        held.append(env.issuer._lock.locked())
        return real(*args, **kwargs)

    monkeypatch.setattr(sessions, "verify_transcript", verify)
    close(env, grant, final_of(env, grant, "expired"))
    assert held == [False]


@pytest.mark.parametrize("store_kind", ["memory", "r2"])
def test_a_stale_lapse_never_overwrites_a_submission(tmp_path, monkeypatch, store_kind):
    fake = _FakeMultiObjectR2()
    monkeypatch.setattr(sandbox_store, "get_s3_client", lambda **kw: fake)
    store = MemorySessionStore() if store_kind == "memory" else R2SessionStore()
    env = build(tmp_path, store=store)
    grant = open_(env)
    live = SessionRecord.from_document(asyncio.run(store.list_recent(NOW))[0])
    submitted = dataclasses.replace(live, state=SUBMITTED, closed_status="graded", closed_at=NOW)
    lapsed = dataclasses.replace(live, state=LAPSED, closed_at=NOW + 9999)
    asyncio.run(store.update(submitted.to_document()))
    asyncio.run(store.update(submitted.to_document()))           # the same write again: fine
    with pytest.raises(sandbox_store.SessionStoreConflict):
        asyncio.run(store.update(lapsed.to_document()))
    (stored,) = asyncio.run(store.list_recent(NOW))
    assert stored["state"] == SUBMITTED and stored["session_id"] == grant.session_id


def test_a_failed_persist_is_retried_then_alerts(tmp_path, monkeypatch, caplog):
    slept = []

    async def no_sleep(seconds):
        slept.append(seconds)

    monkeypatch.setattr(sessions, "_sleep", no_sleep)
    env = build(tmp_path)
    grant = open_(env)
    failures = {"n": 2}
    real_update = env.store.update

    async def flaky(document):
        if failures["n"]:
            failures["n"] -= 1
            raise OSError("bucket down")
        await real_update(document)

    env.store.update = flaky
    asyncio.run(env.issuer.submitted(grant.session_id))
    assert env.store.documents[grant.session_id]["state"] == SUBMITTED and len(slept) == 2

    second = open_(env, request_id="b" * 32, engagement={**CORPUS, "prompt_index": 4})
    assert isinstance(second, Grant), second
    env.store.fail = True
    env.store.update = real_update
    caplog.set_level("ERROR")
    asyncio.run(env.issuer.submitted(second.session_id))
    assert "ALERT" in caplog.text and second.session_id in caplog.text
    assert len(slept) == 2 + sessions.PERSIST_ATTEMPTS - 1


def test_a_request_id_reused_for_another_engagement_conflicts(tmp_path):
    env = build(tmp_path, remaining=5)
    first = open_(env)
    assert open_(env, engagement={**CORPUS, "prompt_index": 4}).reason == "request_conflict"
    assert open_(env) == first


def test_a_malformed_session_document_is_skipped_on_restore(tmp_path, caplog):
    store = MemorySessionStore()
    env = build(tmp_path, store=store)
    grant = open_(env)
    good = dict(store.documents[grant.session_id])
    for n, change in enumerate(({"index": "3"}, {"issued_at": True}, {"state": "weird"},
                                {"job_id": 7}, {"hotkey": None})):
        store.documents[f"bad-{n}"] = {**good, "session_id": f"bad-{n}", **change}
    again = build(tmp_path / "b", store=store)
    assert asyncio.run(again.issuer.restore()) == 1
    again.issuer._new_id = lambda: "s-after-restart"          # the first run used s-0
    assert isinstance(open_(again, hotkey="5Other", request_id="b" * 32), Grant)


def test_voided_sessions_do_not_count_toward_the_open_rate(tmp_path):
    env = build(tmp_path, policy=SandboxPolicy(max_opens_per_hour=1), remaining=5)
    open_(env)

    async def drain():
        env.issuer.void_machine(MACHINE)
        await asyncio.sleep(0)

    asyncio.run(drain())
    assert isinstance(open_(env, request_id="b" * 32), Grant)


def test_a_ledger_that_hangs_is_refused_retryably(tmp_path):
    env = build(tmp_path, policy=SandboxPolicy(io_timeout_s=1))

    async def hang(index):
        await asyncio.sleep(30)

    view = SignedJobView(job=JOB, resolve_task=None, slots_remaining=hang)
    env.issuer._engagements["corpus"] = CorpusEngagements({JOB.job_id: view}.get, env.book,
                                                          env.clock)
    refused = open_(env)
    assert refused.reason == "ledger_unavailable" and refused.retry_after == 10


def test_the_swe_task_resolver_cache_is_bounded_and_not_on_the_class():
    from reliquary.sandbox.tasks import SweTaskResolver

    calls = []

    def sandbox_task(split, index):
        calls.append(index)
        return SimpleNamespace(image=IMAGE, limits=None)

    resolver = SweTaskResolver("train", sandbox_task=sandbox_task, cache_size=2)
    for index in (1, 2, 1, 3, 1, 2):
        asyncio.run(resolver.resolve(index))
    assert calls == [1, 2, 3, 2]



# -- an open_failed close is never paid later ----------------------------------------

def test_an_open_failed_close_can_never_be_paid_later(tmp_path):
    """Hold a graded transcript, close `open_failed` to free the slot, let
    another miner take it, then submit. The late submission is refused, and the other
    miner's reservation stands."""
    env = build(tmp_path, remaining=1)
    grant = open_(env)
    graded = final_of(env, grant, "graded")                       # kept by the miner
    assert close(env, grant, None, reason="open_failed")["state"] == CLOSED
    other = open_(env, hotkey="5Other", request_id="b" * 32)
    assert isinstance(other, Grant)
    assert graded["records"][-1]["body"]["status"] == "graded"
    assert not sessions.session_submittable(env.book.get(grant.session_id).state)
    asyncio.run(env.issuer.submitted(grant.session_id))           # even if called anyway
    assert env.book.get(grant.session_id).state == CLOSED
    assert env.store.documents[grant.session_id]["state"] == CLOSED
    assert env.book.get(other.session_id).state == LIVE
    assert env.book.reserved(JOB.job_id, 3, NOW) == 1


@pytest.mark.parametrize("state,submittable", [
    (LIVE, True), (CLOSED_GRADED, True), (SUBMITTED, False), (CLOSED, False),
    (ABORTED, False), (VOIDED, False), (LAPSED, False), ("unknown", False), (None, False),
])
def test_only_a_live_or_graded_closed_session_is_submittable(state, submittable):
    assert sessions.session_submittable(state) is submittable


def test_only_a_live_or_graded_closed_session_becomes_submitted_in_the_store():
    assert {state for state, moves in sandbox_store.SESSION_TRANSITIONS.items()
            if SUBMITTED in moves} == {LIVE, CLOSED_GRADED, LAPSED}
    assert set(sandbox_store.SESSION_TRANSITIONS) == {LIVE, CLOSED_GRADED, SUBMITTED, CLOSED,
                                                       ABORTED, VOIDED, LAPSED}


# -- the intake's claim -------------------------------------------------------

def claim(env, grant, hotkey="5Hot"):
    return asyncio.run(env.issuer.claim(grant.session_id, hotkey=hotkey))


@pytest.mark.parametrize("closing,claimable", [
    (None, True), ("graded", True), ("aborted", False), ("expired", False),
    ("box_failed", False), ("budget_exhausted", False),
])
def test_only_a_live_or_graded_closed_session_can_be_claimed(tmp_path, closing, claimable):
    env = build(tmp_path)
    grant = open_(env)
    if closing is not None:
        close(env, grant, final_of(env, grant, closing))
    refusal = claim(env, grant)
    assert (refusal is None) is claimable
    if not claimable:
        assert refusal.reason == "session_not_submittable" and refusal.retry_after is None


def test_a_claim_needs_the_sessions_own_hotkey_and_a_known_session(tmp_path):
    env = build(tmp_path)
    grant = open_(env)
    assert claim(env, grant, hotkey="5Other").reason == "session_unknown"
    assert asyncio.run(env.issuer.claim("nope", hotkey="5Hot")).reason == "session_unknown"


def test_a_session_is_claimed_once_until_released(tmp_path):
    env = build(tmp_path)
    grant = open_(env)
    assert claim(env, grant) is None
    busy = claim(env, grant)
    assert busy.reason == "session_claimed" and busy.retry_after == SandboxPolicy().retry_after_s
    asyncio.run(env.issuer.release_claim(grant.session_id))
    assert claim(env, grant) is None


def test_a_submitted_session_cannot_be_claimed(tmp_path):
    env = build(tmp_path)
    grant = open_(env)
    assert claim(env, grant) is None
    asyncio.run(env.issuer.submitted(grant.session_id))
    assert env.book.get(grant.session_id).state == SUBMITTED
    assert claim(env, grant).reason == "session_submitted"


def test_a_drain_a_lapse_or_a_close_never_overrides_a_claimed_session(tmp_path):
    env = build(tmp_path)
    grant = open_(env)
    env.clock.now = grant.expires_at + attest.GRADING_GRACE_S - 10
    assert claim(env, grant) is None

    async def drain_and_lapse():
        env.issuer.void_machine(MACHINE)
        await asyncio.sleep(0)
        env.clock.now = grant.expires_at + attest.GRADING_GRACE_S + 1
        await env.issuer.maintain()

    asyncio.run(drain_and_lapse())
    assert env.book.get(grant.session_id).state == LIVE
    env.clock.now = grant.expires_at + attest.GRADING_GRACE_S
    assert close(env, grant, final_of(env, grant, "expired"))["state"] == LIVE
    asyncio.run(env.issuer.submitted(grant.session_id))
    assert env.book.get(grant.session_id).state == SUBMITTED
    assert env.store.documents[grant.session_id]["state"] == SUBMITTED


def test_a_released_claim_lets_drain_and_lapse_act_again(tmp_path):
    env = build(tmp_path)
    grant = open_(env)
    assert claim(env, grant) is None
    asyncio.run(env.issuer.release_claim(grant.session_id))

    async def drain():
        env.issuer.void_machine(MACHINE)
        await asyncio.sleep(0)

    asyncio.run(drain())
    assert env.book.get(grant.session_id).state == VOIDED
    assert claim(env, grant).reason == "session_not_submittable"


# -- claim time-to-live -------------------------------------------------------

def test_a_claim_older_than_its_ttl_no_longer_freezes_the_session(tmp_path, caplog):
    policy = SandboxPolicy(claim_ttl_s=100)
    env = build(tmp_path, policy=policy)
    grant = open_(env)
    assert claim(env, grant) is None
    env.clock.now = NOW + 100

    async def drain():
        env.issuer.void_machine(MACHINE)
        await asyncio.sleep(0)

    asyncio.run(drain())
    assert env.book.get(grant.session_id).state == LIVE           # still fresh at the ttl
    env.clock.now = NOW + 101
    with caplog.at_level("ERROR", logger="reliquary.sandbox.sessions"):
        asyncio.run(drain())
    assert env.book.get(grant.session_id).state == VOIDED
    assert "ALERT" in caplog.text and grant.session_id in caplog.text


def test_a_stale_claim_can_be_taken_again(tmp_path):
    env = build(tmp_path, policy=SandboxPolicy(claim_ttl_s=100))
    grant = open_(env)
    assert claim(env, grant) is None
    assert claim(env, grant).reason == "session_claimed"
    env.clock.now = NOW + 101
    assert claim(env, grant) is None


def test_a_stale_claim_lets_a_lapse_happen_with_an_alert(tmp_path, caplog):
    env = build(tmp_path, policy=SandboxPolicy(claim_ttl_s=100))
    grant = open_(env)
    env.clock.now = grant.expires_at + attest.GRADING_GRACE_S - 50
    assert claim(env, grant) is None
    env.clock.now = grant.expires_at + attest.GRADING_GRACE_S + 1
    asyncio.run(env.issuer.maintain())
    assert env.book.get(grant.session_id).state == LIVE           # claimed 51 s ago
    env.clock.now += 100
    with caplog.at_level("ERROR", logger="reliquary.sandbox.sessions"):
        asyncio.run(env.issuer.maintain())
    assert env.book.get(grant.session_id).state == LAPSED
    assert "ALERT" in caplog.text


def test_the_default_claim_ttl_covers_a_ledger_turn_and_its_record_write():
    from reliquary.validator.corpus_service import LEDGER_LOCK_TIMEOUT_SECONDS, RECORD_WRITE_ATTEMPTS

    policy = SandboxPolicy()
    assert policy.claim_ttl_s >= (LEDGER_LOCK_TIMEOUT_SECONDS
                                  + RECORD_WRITE_ATTEMPTS * policy.io_timeout_s + 60)
    assert SandboxPolicy.from_env({"RELIQUARY_SANDBOX_CLAIM_TTL_S": "500"}).claim_ttl_s == 500


def test_a_session_lapsed_after_an_on_time_receipt_is_still_claimable(tmp_path):
    env = build(tmp_path)
    grant = open_(env)
    deadline = grant.expires_at + attest.GRADING_GRACE_S
    env.clock.now = deadline + 5
    asyncio.run(env.issuer.maintain())
    assert env.book.get(grant.session_id).state == LAPSED
    late = asyncio.run(env.issuer.claim(grant.session_id, hotkey="5Hot", received=deadline + 1))
    assert late.reason == "session_expired"
    assert asyncio.run(env.issuer.claim(grant.session_id, hotkey="5Hot")).reason == \
        "session_not_submittable"                                  # no receipt: not on time
    assert asyncio.run(env.issuer.claim(grant.session_id, hotkey="5Hot", received=deadline)) is None
    asyncio.run(env.issuer.submitted(grant.session_id))
    assert env.book.get(grant.session_id).state == SUBMITTED
    assert env.store.documents[grant.session_id]["state"] == SUBMITTED


def test_a_claim_received_after_the_deadline_is_refused(tmp_path):
    env = build(tmp_path)
    grant = open_(env)
    deadline = grant.expires_at + attest.GRADING_GRACE_S
    late = asyncio.run(env.issuer.claim(grant.session_id, hotkey="5Hot", received=deadline + 1))
    assert late.reason == "session_expired"
    assert asyncio.run(env.issuer.claim(grant.session_id, hotkey="5Hot", received=deadline)) is None


class _MutatingDict(dict):
    """Grows while iterated, as the event loop may while a thread reads the book."""

    def _grow(self):
        self[f"x-{len(self)}"] = next(iter(self.values()))

    def values(self):
        for value in list(super().values()):
            self._grow()
            yield value
            raise RuntimeError("dictionary changed size during iteration")

    def items(self):
        for item in list(super().items()):
            self._grow()
            yield item
            raise RuntimeError("dictionary changed size during iteration")


def test_the_paid_session_snapshot_never_iterates_the_live_book(tmp_path):
    """`submitted_ids` runs on the intake's thread while the loop mutates the book."""
    env = build(tmp_path)
    grant = open_(env)
    asyncio.run(env.issuer.submitted(grant.session_id))
    env.book._sessions = _MutatingDict(env.book._sessions)
    assert env.book.submitted_ids() == frozenset({grant.session_id})


def test_the_paid_session_snapshot_follows_restore_and_prune(tmp_path):
    env = build(tmp_path)
    grant = open_(env)
    asyncio.run(env.issuer.submitted(grant.session_id))
    book = SessionBook(SandboxPolicy())
    book.restore([env.book.get(grant.session_id)])
    assert book.submitted_ids() == frozenset({grant.session_id})
    book.prune(NOW + 3 * 86400)
    assert book.submitted_ids() == frozenset()


# -- withdraw -------------------------------------------------------

def test_a_withdraw_frees_the_slot_and_the_live_caps(tmp_path):
    policy = SandboxPolicy(max_live_per_hotkey=1, max_live_per_hotkey_job=1)
    env = build(tmp_path, remaining=1, policy=policy)
    grant = open_(env)
    graded = final_of(env, grant, "graded")
    assert close(env, grant, graded)["state"] == CLOSED_GRADED
    assert open_(env, request_id="b" * 32).reason == "live_cap"
    withdrawn = close(env, grant, graded, reason="withdraw")
    assert withdrawn == {"session_id": grant.session_id, "state": CLOSED, "status": "withdrawn"}
    assert env.book.reserved(JOB.job_id, 3, NOW) == 0
    assert env.store.documents[grant.session_id]["state"] == CLOSED
    assert isinstance(open_(env, request_id="b" * 32), Grant)        # slot, live and job caps


def test_a_withdraw_straight_from_live_closes_too(tmp_path):
    env = build(tmp_path)
    grant = open_(env)
    assert close(env, grant, final_of(env, grant, "graded"), reason="withdraw")["state"] == CLOSED
    assert env.book.reserved(JOB.job_id, 3, NOW) == 0


def test_a_submission_after_a_withdraw_is_refused(tmp_path):
    env = build(tmp_path)
    grant = open_(env)
    graded = final_of(env, grant, "graded")
    close(env, grant, graded)
    close(env, grant, graded, reason="withdraw")
    assert not sessions.session_submittable(env.book.get(grant.session_id).state)
    assert claim(env, grant).reason == "session_not_submittable"
    asyncio.run(env.issuer.submitted(grant.session_id))
    assert env.book.get(grant.session_id).state == CLOSED


def test_a_withdraw_needs_the_sessions_own_verified_transcript(tmp_path):
    env = build(tmp_path, remaining=5)
    grant = open_(env)
    other = open_(env, request_id="b" * 32, engagement={**CORPUS, "prompt_index": 4})
    graded = final_of(env, grant, "graded")
    close(env, grant, graded)
    assert close(env, grant, None, reason="withdraw").reason == "transcript_invalid"
    assert close(env, grant, final_of(env, other, "graded"),
                 reason="withdraw").reason == "transcript_invalid"
    forged = final_of(env, grant, "graded")
    forged["records"][-1]["body"]["reward"] = 0.5
    assert close(env, grant, forged, reason="withdraw").reason == "transcript_invalid"
    assert close(env, grant, graded, hotkey="5Other", reason="withdraw").reason == \
        "session_unknown"
    assert env.book.get(grant.session_id).state == CLOSED_GRADED
    env.fleet.ready = False
    assert close(env, grant, graded, reason="withdraw").reason == "directory_unavailable"
    assert env.book.get(grant.session_id).state == CLOSED_GRADED


def test_a_claim_taken_first_wins_over_a_withdraw(tmp_path):
    env = build(tmp_path)
    grant = open_(env)
    graded = final_of(env, grant, "graded")
    close(env, grant, graded)
    assert claim(env, grant) is None
    assert close(env, grant, graded, reason="withdraw")["state"] == CLOSED_GRADED
    asyncio.run(env.issuer.submitted(grant.session_id))
    assert env.book.get(grant.session_id).state == SUBMITTED


def test_a_withdraw_settled_first_wins_over_a_claim(tmp_path):
    env = build(tmp_path)
    grant = open_(env)
    graded = final_of(env, grant, "graded")
    close(env, grant, graded)
    assert close(env, grant, graded, reason="withdraw")["state"] == CLOSED
    assert claim(env, grant).reason == "session_not_submittable"
    assert env.book.get(grant.session_id).state == CLOSED


def test_a_claim_landing_during_a_withdraws_verification_wins(tmp_path, monkeypatch):
    env = build(tmp_path)
    grant = open_(env)
    graded = final_of(env, grant, "graded")
    close(env, grant, graded)
    real = sessions.verify_transcript

    def verify_while_claimed(*args, **kwargs):
        result = real(*args, **kwargs)
        assert env.book.claim(grant.session_id, NOW)
        return result

    monkeypatch.setattr(sessions, "verify_transcript", verify_while_claimed)
    assert close(env, grant, graded, reason="withdraw")["state"] == CLOSED_GRADED
    asyncio.run(env.issuer.submitted(grant.session_id))
    assert env.book.get(grant.session_id).state == SUBMITTED   # paid once, never withdrawn


def test_the_close_request_accepts_withdraw():
    from reliquary.protocol.sandbox_session import SandboxSessionCloseRequest

    request = SandboxSessionCloseRequest(miner_hotkey="5Hot", request_id="a" * 32, at=1,
                                         session_id="s-0", reason="withdraw",
                                         transcript={"token": {}, "records": []},
                                         signature="00")
    assert request.reason == "withdraw"
    with pytest.raises(ValueError):
        SandboxSessionCloseRequest(miner_hotkey="5Hot", request_id="a" * 32, at=1,
                                   session_id="s-0", reason="cancel", signature="00")


def test_a_withdraw_is_signed_apart_from_a_final():
    from reliquary.protocol.signatures import build_sandbox_close_binding

    body = {"miner_hotkey": "5Hot", "request_id": "a" * 32, "at": 1, "session_id": "s-0",
            "transcript": {"token": {}, "records": []}, "signature": "00"}
    kw = {"validator_hotkey": "5Val", "path": "/corpus/sandbox/sessions/s-0/close"}
    assert build_sandbox_close_binding({**body, "reason": "withdraw"}, **kw) != \
        build_sandbox_close_binding({**body, "reason": "final"}, **kw)


# -- store errors are retryable; no slow I/O under the lock ----

def _with_view(env, *, slots=None, resolve=None, banned=None):
    async def default_resolve(index):
        return ResolvedTask(IMAGE, {})

    async def default_slots(index):
        return env.left["n"]

    view = SignedJobView(job=JOB, resolve_task=resolve or default_resolve,
                         slots_remaining=slots or default_slots, is_banned=banned)
    env.issuer._engagements["corpus"] = CorpusEngagements({JOB.job_id: view}.get, env.book,
                                                          env.clock)


@pytest.mark.parametrize("error", [
    lambda: __import__("fastapi").HTTPException(503, "corpus_store_unavailable"),
    lambda: OSError("bucket down"),
    lambda: RuntimeError("anything the store raises"),
])
@pytest.mark.parametrize("where", ["slots", "banned"])
def test_a_store_error_during_an_open_is_a_retryable_ledger_refusal(tmp_path, error, where):
    """Never a bare 500 (which the miner counts toward stopping the hotkey)."""
    env = build(tmp_path)

    async def failing(_):
        raise error()

    _with_view(env, **{where: failing})
    refused = open_(env)
    assert refused.reason == "ledger_unavailable"
    assert refused.retry_after == env.issuer.policy.retry_after_s
    assert env.book.reserved(JOB.job_id, 3, NOW) == 0


def test_a_task_that_cannot_be_resolved_is_a_retryable_refusal(tmp_path):
    env = build(tmp_path)

    async def failing(index):
        raise OSError("registry unreachable")

    _with_view(env, resolve=failing)
    refused = open_(env)
    assert (refused.reason, refused.retry_after) == ("task_unavailable", 10)


def test_a_claim_is_not_delayed_by_a_slow_open(tmp_path):
    """The ledger read, the ban check and the task resolution run before the issuer
    lock, so an intake's claim never waits behind them."""
    import time as _time

    env = build(tmp_path)
    first = open_(env, hotkey="5Other", request_id="b" * 32)

    async def slow_slots(index):
        await asyncio.sleep(2.0)
        return 2

    _with_view(env, slots=slow_slots)

    async def go():
        opening = asyncio.create_task(env.issuer.open(hotkey="5Hot", request_id="c" * 32,
                                                      engagement=CORPUS))
        await asyncio.sleep(0.1)
        started = _time.monotonic()
        refused = await env.issuer.claim(first.session_id, hotkey="5Other", received=NOW)
        waited = _time.monotonic() - started
        return refused, waited, await opening

    refused, waited, granted = asyncio.run(go())
    assert refused is None and waited < 0.5
    assert isinstance(granted, Grant)


def test_a_claim_waits_a_bounded_time_for_the_lock_then_is_busy(tmp_path):
    env = build(tmp_path, policy=SandboxPolicy(claim_wait_s=1))
    grant = open_(env)

    async def go():
        await env.issuer._lock.acquire()          # a store write that hangs under the lock
        try:
            return await env.issuer.claim(grant.session_id, hotkey="5Hot", received=NOW)
        finally:
            env.issuer._lock.release()

    refused = asyncio.run(go())
    assert refused.reason == "session_busy" and refused.retry_after == 10
    assert not env.book.is_claimed(grant.session_id)
    assert asyncio.run(env.issuer.claim(grant.session_id, hotkey="5Hot", received=NOW)) is None


def test_the_claim_wait_is_a_setting():
    assert SandboxPolicy().claim_wait_s == 5
    assert SandboxPolicy.from_env({"RELIQUARY_SANDBOX_CLAIM_WAIT_S": "2"}).claim_wait_s == 2


def test_concurrent_opens_never_overbook_a_prompt(tmp_path):
    """The free slots read before the lock are re-checked under it against the
    reservations made meanwhile."""
    env = build(tmp_path, remaining=1)

    async def slow_slots(index):
        await asyncio.sleep(0.2)
        return env.left["n"]

    _with_view(env, slots=slow_slots)

    async def go():
        return await asyncio.gather(*(
            env.issuer.open(hotkey=hotkey, request_id=hotkey[-1] * 32, engagement=CORPUS)
            for hotkey in ("5HotA", "5HotB", "5HotC")))

    outcomes = asyncio.run(go())
    assert sum(isinstance(o, Grant) for o in outcomes) == 1
    assert sorted(o.reason for o in outcomes if not isinstance(o, Grant)) == \
        ["prompt_unavailable"] * 2
    assert env.book.reserved(JOB.job_id, 3, NOW) == 1


def test_a_request_resent_while_its_first_send_is_in_flight_gets_the_same_token(tmp_path):
    env = build(tmp_path, remaining=5)

    async def slow_slots(index):
        await asyncio.sleep(0.2)
        return env.left["n"]

    _with_view(env, slots=slow_slots)

    async def go():
        return await asyncio.gather(*(env.issuer.open(hotkey="5Hot", request_id="a" * 32,
                                                      engagement=CORPUS) for _ in range(2)))

    first, again = asyncio.run(go())
    assert isinstance(first, Grant) and again == first
    assert len(env.fleet.issued) == 1 and len(env.store.documents) == 1
    assert env.book.reserved(JOB.job_id, 3, NOW) == 1


def test_refused_opens_are_rate_limited_per_hotkey_before_any_ledger_read(tmp_path):
    env = build(tmp_path, policy=SandboxPolicy(max_refused_opens_per_minute=3), remaining=0)
    reads = []

    async def counted(index):
        reads.append(index)
        return env.left["n"]

    _with_view(env, slots=counted)
    for n in range(3):
        assert open_(env, request_id=f"{n}" * 32).reason == "prompt_unavailable"
    refused = open_(env, request_id="9" * 32)
    assert refused.reason == "open_refused_rate" and refused.retry_after == 60
    assert len(reads) == 3
    assert open_(env, hotkey="5Other", request_id="8" * 32).reason == "prompt_unavailable"
    env.clock.now = NOW + 61                       # the window passed
    env.left["n"] = 2
    assert isinstance(open_(env, request_id="7" * 32), Grant)


def test_the_refused_open_rate_is_a_setting():
    assert SandboxPolicy().max_refused_opens_per_minute == 60
    assert SandboxPolicy.from_env({"RELIQUARY_SANDBOX_MAX_REFUSED_OPENS_PER_MINUTE": "7"}) \
        .max_refused_opens_per_minute == 7


def test_maintenance_forgets_refused_opens_past_the_minute(tmp_path):
    env = build(tmp_path, remaining=0)
    assert open_(env).reason == "prompt_unavailable"
    assert "5Hot" in env.issuer._refused_opens
    env.clock.now = NOW + 61
    asyncio.run(env.issuer.maintain())
    assert env.issuer._refused_opens == {}


# -- re-review N1: a slot read before the lock is re-read when the prompt moved ---------

def test_a_slot_read_made_stale_by_a_submission_is_read_again_under_the_lock(tmp_path):
    """The reviewer's probe: Y reads 2 free slots, blocks in task resolution; X's
    submission consumes a slot and ends its reservation; W takes the last slot. Y must
    not be granted on its stale read (2 live reservations for 1 slot)."""
    env = build(tmp_path)
    left = {"n": 1}
    gate = asyncio.Event()
    blocking = {"on": False}
    reads = []

    async def slots(index):
        reads.append(left["n"])
        return left["n"]

    async def resolve(index):
        if blocking["on"]:
            await gate.wait()
        return ResolvedTask(IMAGE, {})

    _with_view(env, slots=slots, resolve=resolve)

    async def main():
        x = await env.issuer.open(hotkey="5X", request_id="a" * 32, engagement=CORPUS)
        assert isinstance(x, Grant)
        left["n"] = 2
        blocking["on"] = True
        y = asyncio.create_task(env.issuer.open(hotkey="5Y", request_id="b" * 32,
                                                engagement=CORPUS))
        await asyncio.sleep(0.05)                    # Y read 2, waits in resolve
        assert await env.issuer.claim(x.session_id, hotkey="5X", received=NOW) is None
        left["n"] = 1                                # the ledger consumed X's slot
        await env.issuer.submitted(x.session_id)
        blocking["on"] = False
        w = await env.issuer.open(hotkey="5W", request_id="d" * 32, engagement=CORPUS)
        gate.set()
        return w, await y

    w, y = asyncio.run(main())
    assert isinstance(w, Grant)
    assert not isinstance(y, Grant) and y.reason == "prompt_unavailable"
    assert env.book.reserved(JOB.job_id, 3, NOW) == 1
    assert reads[-1] == 1                            # Y read the ledger again


def test_an_unmoved_prompt_is_not_read_again(tmp_path):
    env = build(tmp_path, remaining=3)
    reads = []

    async def slots(index):
        reads.append(index)
        return env.left["n"]

    _with_view(env, slots=slots)
    assert isinstance(open_(env), Grant)
    assert isinstance(open_(env, hotkey="5Other", request_id="b" * 32), Grant)
    assert reads == [3, 3]                           # one read per open


def test_a_failed_re_read_is_a_retryable_ledger_refusal(tmp_path):
    env = build(tmp_path, remaining=2)
    gate = asyncio.Event()
    state = {"block": False, "fail": False}

    async def slots(index):
        if state["fail"]:
            raise OSError("bucket down")
        return env.left["n"]

    async def resolve(index):
        if state["block"]:
            await gate.wait()
        return ResolvedTask(IMAGE, {})

    _with_view(env, slots=slots, resolve=resolve)

    async def main():
        x = await env.issuer.open(hotkey="5X", request_id="a" * 32, engagement=CORPUS)
        state["block"] = True
        y = asyncio.create_task(env.issuer.open(hotkey="5Y", request_id="b" * 32,
                                                engagement=CORPUS))
        await asyncio.sleep(0.05)
        await env.issuer.close(hotkey="5X", session_id=x.session_id, reason="open_failed",
                               transcript=None)          # the prompt moved
        state["fail"] = True
        gate.set()
        return await y

    refused = asyncio.run(main())
    assert (refused.reason, refused.retry_after) == ("ledger_unavailable", 10)


def test_a_corpus_engagement_never_loads_the_rl_module():
    import subprocess
    import sys
    code = (
        "import sys\n"
        "from reliquary.sandbox.sessions import SandboxPolicy, SessionBook, SessionRecord\n"
        "book = SessionBook(SandboxPolicy())\n"
        "rec = SessionRecord(session_id='s', hotkey='h', request_id='r', engagement_sha256='e', kind='corpus',\n"
        "    engagement='corpus:job:1', env='x', split='train', index=0, checkpoint='c', job_id='j',\n"
        "    prompt_index=0, machine_id='m', issued_at=0, expires_at=1, token_sha256='t')\n"
        "book.add(rec)\n"
        "book.add(rec)\n"
        "assert 'reliquary.protocol.service_episode' not in sys.modules\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def _claims(env, grant):
    return attest.verify_session_token(grant.token, {"v1": attest.public_key_from_b64(env.validator.public_key_b64)})


def test_a_functions_job_asks_the_gateway_for_tools_v3(tmp_path):
    from reliquary.environment.agentic_swe import NATIVE_DIGESTS
    from tests.unit.test_corpus_job_signed_sandbox import sandbox_spec

    native = {"id": "native", "version": "1", "digest": NATIVE_DIGESTS["qwen38"]}
    job = parse_job(_manifest(episode=signed_episode(sandbox=sandbox_spec(tools=["functions"]),
                                                     harness_spec=native)))
    env = build(tmp_path, job=job)
    grant = asyncio.run(env.issuer.open(hotkey="5Hot", request_id="a" * 32,
                                        engagement={**CORPUS, "job_id": job.job_id}))
    from reliquary_sandbox.attest.records import FUNCTIONS_TOOLS_VERSION

    assert grant.token["claims"]["tools_version"] == FUNCTIONS_TOOLS_VERSION == "reliquary-tools/3"
    assert _claims(env, grant).tools_version == "reliquary-tools/3"


def test_a_legacy_job_token_has_no_tools_version(tmp_path):
    env = build(tmp_path)
    grant = open_(env)
    claims = _claims(env, grant)
    assert "tools_version" not in grant.token["claims"] and claims.tools_version is None
    # The token is the one a build without tools_version signed: the same claims, the same bytes.
    legacy = dict(grant.token["claims"])
    assert set(legacy) == {f for f in attest.SessionClaims.__dataclass_fields__ if f != "tools_version"}
    assert attest.issue_session_token(attest.SessionClaims.from_dict(legacy), env.validator) == grant.token
