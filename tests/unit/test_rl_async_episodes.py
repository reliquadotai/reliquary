"""Episodes (multi-turn, signed sandboxes) on the async RL path (rl-async-design.md §4.10): the submission wire,
the draw keyed per model-token position across turns (miner == validator == trainer), the validator's lease-bound
verification of the signed transcripts and the token structure (the window path's checks), the trainer's mask
(only model tokens get loss, substitution and match), the audit forward, the lease engagement of the sandbox
issuer and the miner's episode generator."""
from __future__ import annotations

import asyncio
import random
from types import SimpleNamespace

import pytest

from reliquary.environment import forced_sampling as fs
from reliquary.protocol.rl_draw import lease_uniforms
from reliquary.protocol.rl_submit import episode_spans  # noqa: E402
from reliquary.protocol.service_episode import EpisodeWireError, rl_lease_engagement
from reliquary.validator.rl_buffer import SubmittedGroup

NONCE = "cd" * 32
SPANS = ((0, 6), (9, 13), (16, 21))                 # three model turns, two observations (3 tokens each)
COMPLETION = 21


# --- wire --------------------------------------------------------------------------------------------------------
def episode(spans=SPANS, stop="agent_completed", transcript=None) -> dict:
    return {"spans": [list(s) for s in spans], "stop": stop, "transcript": transcript or {"token": {}, "records": []}}


def test_episode_spans_are_read_strictly():
    assert episode_spans(episode(), COMPLETION) == SPANS
    for bad in (((1, 6), (9, 21)),                     # the completion starts on a model turn
                ((0, 6), (9, 20)),                     # ...and ends on one
                ((0, 6), (5, 21)),                     # overlapping
                ((0, 6), (6, 6), (9, 21)),             # empty
                ((0, 6), (9, 22))):                    # outside
        with pytest.raises(ValueError):
            episode_spans(episode(bad), COMPLETION)
    with pytest.raises(ValueError):
        episode_spans({**episode(), "extra": 1}, COMPLETION)
    with pytest.raises(ValueError):
        episode_spans({**episode(), "spans": [[0, 6.0], [9, 21]]}, COMPLETION)


def test_the_lease_engagement_names_the_lease_and_the_rollout():
    assert rl_lease_engagement("ab12", 3) == "rl-lease:ab12:3"
    for lease_id, index in (("a:b", 0), ("", 0), ("a" * 65, 0), ("ab", -1), ("ab", 128), ("ab", True)):
        with pytest.raises(EpisodeWireError):
            rl_lease_engagement(lease_id, index)


# --- the draw across turns ---------------------------------------------------------------------------------------


# --- trainer -----------------------------------------------------------------------------------------------------


# --- audit -------------------------------------------------------------------------------------------------------
def test_the_audit_judges_model_positions_only(monkeypatch):
    from reliquary.services.exploration import AUDIT_FAILURE_STATISTICAL
    from reliquary.validator import rl_audit, verifier
    from tests.unit.test_rl_audit import PROMPT, TinyLM, _transitions

    monkeypatch.setattr(verifier, "draw_settings", lambda: verifier.DrawSettings(
        draw=fs.DRAW_GUMBEL_MAX, t=1.0, top_k=0, top_p=1.0, stochastic_threshold=0.99, boundary_epsilon=0.05))
    monkeypatch.setattr(verifier, "lm_head_fp32", lambda: True)
    table = _transitions()

    def pick(last, u):
        return int(fs.pick_rows(table[last:last + 1], [u], draw=fs.DRAW_GUMBEL_MAX)[0])

    spans = ((0, 40), (44, 84), (88, 128))
    rng = random.Random(0)

    def group(nonce):
        base = SubmittedGroup("L", "A", "env", 9, 3, NONCE, 0.0, (0.0,) * 16, (False,) * 16, PROMPT,
                              ((0,) * 128,) * 16, (None,) * 16, (spans,) * 16)
        completions = []
        for i in range(16):
            uniforms = lease_uniforms(nonce, 9, 3, i, 120)
            completions.append(_episode_completion_from(pick, uniforms, spans, rng))
        return SubmittedGroup(**{**base.__dict__, "completions": tuple(completions)})

    honest = group(NONCE)
    assert rl_audit.audit_forward(TinyLM(table))(honest).passed is True
    diagnostics = rl_audit.rollout_draw_diagnostics(TinyLM(table), honest, 0)
    assert diagnostics.n_positions == 120                     # observations never judged
    as_single_turn = SubmittedGroup(**{**honest.__dict__, "spans": None})
    assert rl_audit.audit_forward(TinyLM(table))(as_single_turn).passed is False
    other = rl_audit.audit_forward(TinyLM(table))(group("ab" * 32))
    assert other.passed is False and other.failure_class == AUDIT_FAILURE_STATISTICAL


def _episode_completion_from(pick, uniforms, spans, rng):
    tokens, last, t = [], 20, 0
    for k, (start, end) in enumerate(spans):
        if k:
            tokens += [rng.randrange(32) for _ in range(start - len(tokens))]
            last = tokens[-1]
        for _ in range(end - start):
            last = pick(last, uniforms[t])
            tokens.append(last)
            t += 1
    return tuple(tokens)


# --- the validator: signed transcripts bound to the lease --------------------------------------------------------
LEASE_K = 3


def _lease(**kw):
    from tests.unit.episode_v2_fixtures import EPISODE, TASK

    values = dict(lease_id="lease1", hotkey="5Hot", environment=EPISODE, prompt_idx=TASK, checkpoint=LEASE_K,
                  nonce=NONCE, issued_at=0.0, expires_at=1e12, state="open")
    values.update(kw)
    return SimpleNamespace(**values)


# --- the sandbox issuer's lease engagement -----------------------------------------------------------------------
def test_the_lease_engagement_grants_one_session_per_open_lease_rollout(tmp_path):
    pytest.importorskip("reliquary_sandbox.attest")
    from reliquary.sandbox.rl_engagements import EpisodeEnvironmentView, RlLeaseEngagements
    from reliquary.sandbox.sessions import EngagementTerms, Refusal
    from reliquary.sandbox.tasks import ResolvedTask
    from reliquary.validator.rl_lease_quota import QuotaConfig, QuotaController
    from reliquary.validator.rl_leases import LeaseBook, LeaseBookConfig, LeaseRequest
    from tests.unit.episode_v2_fixtures import EPISODE, episode_contract

    now = 1_800_000_000.0
    leases = LeaseBook(tmp_path / "l.sqlite3", LeaseBookConfig(expiry_s={EPISODE: 600.0}),
                       quota=QuotaController(QuotaConfig(initial=8, ceiling=8)), clock=lambda: now)
    leases.adopt_checkpoint(2)
    lease = leases.grant([LeaseRequest("5Hot", EPISODE, (11,), 2)])[0].leases[0]
    policy = episode_contract().episode_policy(EPISODE)

    async def resolve(index):
        return ResolvedTask("img@sha256:" + "a" * 64, {})

    held = set()
    sessions = SimpleNamespace(policy=SimpleNamespace(io_timeout_s=5.0, retry_after_s=1.0, open_window_s=600),
                               engagement_held=lambda name: name in held, open_refusal=lambda hotkey, at: None)
    book = RlLeaseEngagements(book=leases, sessions=sessions, clock=lambda: now,
                              environments=lambda env: EpisodeEnvironmentView(policy, resolve)
                              if env == EPISODE else None)

    def terms(hotkey, lease_id, index):
        return asyncio.run(book.terms(hotkey, {"kind": "rl_lease",
                                               "lease": {"lease_id": lease_id, "rollout_index": index}}))

    got = terms("5Hot", lease.lease_id, 5)
    assert isinstance(got, EngagementTerms) and got.exclusive
    assert (got.engagement, got.checkpoint, got.index, got.env) == (
        f"rl-lease:{lease.lease_id}:5", "k2", 11, policy.sandbox_env)
    assert got.still_valid() is None and got.tools_version is None
    held.add(got.engagement)
    assert terms("5Hot", lease.lease_id, 5).reason == "engagement_taken"
    assert terms("5Other", lease.lease_id, 6).reason == "lease_not_yours"
    assert terms("5Hot", lease.lease_id, 16).reason == "seed_out_of_pool"
    assert terms("5Hot", "nope", 0).reason == "lease_closed"
    assert isinstance(asyncio.run(book.terms("5Hot", {"kind": "rl_lease", "lease": {"lease_id": lease.lease_id}})),
                      Refusal)
    leases.submit(lease.lease_id, "5Hot", in_zone=False, now=now)
    assert terms("5Hot", lease.lease_id, 7).reason == "lease_closed"
    assert got.still_valid().reason == "lease_closed"                   # checked again under the issuer lock
    # A functions env's lease asks the gateway for reliquary-tools/3.
    import dataclasses

    policy = dataclasses.replace(policy, tools=("functions",))
    granted = leases.grant([LeaseRequest("5Third", EPISODE, (12,), 2)])[0]
    assert granted.leases, granted
    lease = granted.leases[0]
    assert terms("5Third", lease.lease_id, 0).tools_version == "reliquary-tools/3"
    leases.close()


# --- the miner's episode generator -------------------------------------------------------------------------------
class _Result:
    def __init__(self, index, ok=True, final_status=None):
        self.session_id, self.ok, self.final_status = f"s{index}", ok, final_status
        self.transcript = {"token": {"i": index}}
        self.stop, self.reward = "agent_completed", 1.0
        self.released = self.submitted_called = False

    async def release(self):
        self.released = True

    def submitted(self):
        self.submitted_called = True


class _Runner:
    def __init__(self, fail=None, abort_once=(), refused=None):
        self.fail, self.abort_once, self.runs, self.results = fail, set(abort_once), [], []
        self.refused = dict(refused or {})                  # index -> how many opens a full machine refuses

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return None

    async def run(self, index, on_session=None):
        on_session(f"s{index}")
        self.runs.append(index)
        if index in self.abort_once:
            self.abort_once.discard(index)
            return _Result(index, ok=False, final_status="aborted")
        if self.refused.get(index):
            self.refused[index] -= 1
            return _Result(index, ok=False, final_status="open_refused")
        result = _Result(index)
        self.results.append(result)
        return result


# --- miner throughput: one vLLM call for a batch of leases -------------------------------------------------------
