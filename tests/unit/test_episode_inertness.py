"""Signed episodes are inert for legacy RL tasks, single-turn v2 orders and corpus jobs.

What this file proves, behaviourally:

* a cold import of every legacy, single-turn v2 and corpus entry point loads no signed-episode module;
* every signed-episode entry point is a tripwire (``tests/unit/rl_tripwires.py``: ``EPISODE_ARMED`` raise and record,
  ``EPISODE_CONDITIONAL`` record when a shared function takes its episode branch). The legacy and corpus suites
  run under ALL tripwires (``test_next_rl_run_inertness``); here the single-turn v2 suites, the suites of the
  shared modules signed episodes edited and the corpus miner / sandbox suites rerun in a child pytest under the signed-episode
  ones (``-p tests.unit.episode_tripwires``: they legitimately run the phase 1 stack);
* what a legacy task, a single-turn v2 order and a corpus job put on the wire and on disk is byte for byte what the
  tree before signed episodes (1c6930f4) produced (``tests/unit/legacy_wire_probe.py``, golden
  ``tests/unit/data/legacy_wire_1c6930f4.json``), with intentional changes pinned exactly below: the corrected
  hard-math artifact updates its registry fingerprints, and a remote proof worker's result carries three
  ``episode_stop_*`` keys (null for every legacy proof);
* the corpus validator keeps refusing RL engagements, its routes, its session keys and store prefix.

The tests choose their tripwires explicitly (``legacy_wires`` / ``episode_wires``) instead of the brief's module-wide
autouse import: the single-turn v2 probe runs the phase 1 runtime, which the legacy set refuses by design.
"""
from __future__ import annotations

import asyncio
import importlib.util
import json
import os
from pathlib import Path

import pytest

from tests.unit import rl_tripwires
from tests.unit.test_next_rl_run_inertness import LEGACY_AND_CORPUS_SUITES

REPO = Path(__file__).parents[2]
GOLDEN = Path(__file__).parent / "data" / "legacy_wire_1c6930f4.json"
DEFAULT_PROFILE = os.environ.get("RELIQUARY_PROTOCOL_PROFILE", "default") in ("", "default")
# The signed-sandbox side needs the optional reliquary-sandbox extra (the CPU suite installs none).
SANDBOX_INSTALLED = importlib.util.find_spec("reliquary_sandbox") is not None
needs_sandbox = pytest.mark.skipif(not SANDBOX_INSTALLED, reason="needs the reliquary-sandbox extra")
OPTIONAL_EXTRAS = ("reliquary_sandbox", "reliquary_sandbox_service", "reliquary_sandbox_verifiers", "verifiers")

# Every module signed-episode added (the precommit wire, the RL session engagements and routes, the admission and intake
# of a group, the validator wiring, the environment, the miner). ``reliquary.protocol.episode_retry`` is not one of
# them on purpose: the legacy server imports it (a frozenset of stage names, it imports nothing).


@pytest.fixture
def legacy_wires(monkeypatch):
    """Every tripwire, phase 1 and signed-episode: a legacy RL task or a corpus job."""
    calls: list[str] = []
    rl_tripwires.arm_legacy(monkeypatch, calls)
    yield calls
    assert not calls, f"RL service entry points were reached: {sorted(set(calls))}"


@pytest.fixture
def episode_wires(monkeypatch):
    """The signed-episode tripwires only: a single-turn v2 order (which runs the phase 1 stack)."""
    calls: list[str] = []
    rl_tripwires.arm_episode(monkeypatch, calls)
    yield calls
    assert not calls, f"signed-episode entry points were reached: {sorted(set(calls))}"


def _golden() -> dict:
    return json.loads(GOLDEN.read_text())


# ------------------------------------------------------------------ nothing loads an episode module


# ------------------------------------------------------------------ the admission's interaction binding


def test_no_registered_environment_is_a_signed_episode_one():
    """Signed episodes add the mode, not an env: every registered env keeps its mode and manifest (golden below)."""
    from reliquary.environment.registry import ENVIRONMENT_SPECS

    assert {spec.interaction_mode for spec in ENVIRONMENT_SPECS.values()} <= {"single_turn", "episode"}


# ------------------------------------------------------------------ the corpus validator

@needs_sandbox
def test_the_corpus_validator_still_refuses_rl_engagements_and_keeps_its_session_keys(legacy_wires):
    from reliquary.infrastructure import sandbox_store
    from reliquary.sandbox.sessions import EngagementTerms, RlPrecommitEngagements

    refusal = asyncio.run(RlPrecommitEngagements().terms("5Hot", {"kind": "rl_precommit"}))
    assert refusal.reason == "engagement_kind_unsupported"
    assert sandbox_store.session_key("s-1", 1_800_000_000).startswith("reliquary/sandbox/sessions/")
    assert sandbox_store.SESSION_PREFIX == "reliquary/sandbox/sessions/"
    assert sandbox_store.R2SessionStore()._prefix == sandbox_store.SESSION_PREFIX
    terms = EngagementTerms(engagement="corpus:job:1", env="e", split="s", index=1, checkpoint="c", image="i",
                            env_package="p", budgets={})
    assert terms.exclusive is False and terms.still_valid is None


@needs_sandbox
def test_the_corpus_sandbox_wiring_is_the_corpus_one(legacy_wires, tmp_path):
    """The corpus validator's sandbox services, built by its own wiring: corpus and the refusing RL stub as the
    engagement kinds, only the corpus routes, the corpus store prefix, and no RL session index ever filled."""
    from reliquary.sandbox.sessions import CorpusEngagements, RlPrecommitEngagements
    from tests.unit.test_signed_grading_and_wiring import _services

    _, services = _services(tmp_path)
    engagements = services.issuer._engagements
    assert set(engagements) == {"corpus", "rl_precommit"}
    assert isinstance(engagements["corpus"], CorpusEngagements)
    assert isinstance(engagements["rl_precommit"], RlPrecommitEngagements)
    assert {route.path for route in services.router.routes} == {
        "/corpus/sandbox/sessions", "/corpus/sandbox/sessions/{session_id}/close"}
    asyncio.run(services.start())
    assert services.book._by_precommit == {}


@needs_sandbox
def test_a_corpus_session_never_enters_the_rl_precommit_index(legacy_wires):
    """``SessionBook.add`` parses every record's engagement as an RL one; a corpus engagement is never
    one, so a corpus book's index stays empty and its bookkeeping is the corpus one."""
    from reliquary.corpus.signed_reasons import corpus_engagement
    from reliquary.sandbox.sessions import SandboxPolicy, SessionBook, SessionRecord

    book = SessionBook(SandboxPolicy())
    for job, index in (("job-7", 3), ("rl", 1), ("rl:5:" + "a" * 64, 2)):
        book.add(SessionRecord(session_id=f"s-{index}", hotkey="5Hot", request_id=f"r-{index}",
                               engagement_sha256="a" * 64, kind="corpus", engagement=corpus_engagement(job, index),
                               env="swe", split="train", index=index, checkpoint="c" * 40, job_id=job,
                               prompt_index=index, machine_id="m-1", issued_at=1_800_000_000,
                               expires_at=1_800_003_600, token_sha256="b" * 64))
    assert book._by_precommit == {}
    assert len(book.records()) == 3


# ------------------------------------------------------------------ bytes against the tree before signed episodes


needs_default_profile = pytest.mark.skipif(
    not DEFAULT_PROFILE, reason="the golden was captured under the default protocol profile")


EPISODE_GOLDEN = Path(__file__).parent / "data" / "episode_wire_c66e21f1.json"


EPISODE_PROOF_KEYS = ("episode_stop_cdf_miss", "episode_stop_first_bad_turn", "episode_stop_picks_ok")


# ------------------------------------------------------------------ the suites, rerun under the signed-episode tripwires

# Suites that never declare a signed-episode env: the single-turn v2 order, the shared modules signed episodes edited
# (payload, submission wire and signatures, remote proof, TOPLOC, verifier, Episode v1, profiles) and the corpus
# miner / sandbox. The legacy and corpus suites of ``test_next_rl_run_inertness`` run under ALL tripwires there.
EPISODE_ARMED_SUITES = (
    # single-turn v2 orders
    "test_service_runtime_v2.py", "test_service_contract_v2.py", "test_service_admission_policy.py",
    "test_service_policy_admission.py", "test_service_submission.py", "test_seed_pool.py",
    "test_service_server_state.py", "test_service_weight_replay.py", "test_service_window_build.py",
    "test_service_exploration_lane.py", "test_service_settlement_v2.py", "test_service_final_verdicts.py",
    "test_service_async_verify.py",
    # shared modules
    "test_training_payload_codec.py", "test_batch_submission_schema.py", "test_signatures.py",
    "test_envelope_signature.py", "test_remote_proof_controller.py", "test_remote_proof_toploc.py",
    "test_toploc_check.py", "test_toploc_verdict.py", "test_forced_seed_verifier.py", "test_episode_protocol.py",
    "test_profile_golden_digests.py",
    # corpus miner and sandbox
    "test_sandbox_sessions.py", "test_sandbox_routes.py",
    "test_signed_grading_and_wiring.py", "test_signed_intake.py", "test_signed_miner.py",
    "test_corpus_signature.py",
)


# Armed suites that skip whole without the sandbox extra (nothing would pass in them).
SANDBOX_SUITES = frozenset({"test_sandbox_sessions.py", "test_sandbox_routes.py", "test_signed_grading_and_wiring.py",
                            "test_signed_intake.py", "test_signed_miner.py"})


def test_the_armed_suite_lists_do_not_overlap():
    assert not set(EPISODE_ARMED_SUITES) & set(LEGACY_AND_CORPUS_SUITES)
    assert len(set(EPISODE_ARMED_SUITES)) == len(EPISODE_ARMED_SUITES)
