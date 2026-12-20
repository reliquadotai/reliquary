"""The episode-group miner."""
import asyncio
import inspect
from types import SimpleNamespace

import pytest

bt = pytest.importorskip("bittensor")
attest = pytest.importorskip("reliquary_sandbox.attest")

from reliquary.miner import engine as engine_module  # noqa: E402
from reliquary.miner.agentic_episode import EpisodeResult  # noqa: E402
from reliquary.protocol.sandbox_session import SessionRefused  # noqa: E402
from reliquary.protocol.service_episode import EpisodePrecommit  # noqa: E402
from reliquary.protocol.submission import RejectReason  # noqa: E402
from reliquary.protocol.toploc import span_chunk_count  # noqa: E402
from tests.unit.episode_v2_fixtures import EPISODE, play_episode
from tests.unit.sandbox_fixtures import NOW  # noqa: E402

MINER = bt.Keypair.create_from_uri("//Alice")
VALIDATOR = bt.Keypair.create_from_uri("//Bob")
CAPS = {"max_total_tokens": 4096, "max_tokens_per_turn": 512, "max_model_len": 4096}   # episode_block's
CHUNK = 32


class Sessions:
    validator_hotkey, prefix = VALIDATOR.ss58_address, "/rl"

    def __init__(self, refuse=()):
        self.bodies, self.refuse = [], list(refuse)

    def precommit(self, body):
        self.bodies.append(body)
        if self.refuse:
            raise self.refuse.pop(0)
        return {"precommit_sha256": EpisodePrecommit.from_dict(body["precommit"]).sha256, "created": True}


class Runner:
    """A played pool: ``rewards[seed]`` is the graded reward (None: the episode did not end graded); a seed in
    ``stops`` ends with that raw stop; one in ``refused`` gets no session; one in ``crash`` raises mid-episode."""

    def __init__(self, keys, rewards, *, refused=(), stops=None, crash=(), submit_by=None, slow=(), aborted=None):
        self.keys, self.rewards, self.refused, self.crash = keys, rewards, set(refused), set(crash)
        self.stops, self.submit_by = dict(stops or {}), submit_by
        self.slow, self.aborted = set(slow), dict(aborted or {})    # aborted: seed -> plays ending aborted
        self.released, self.submitted, self.played, self.entered, self.runs = [], [], {}, [], []
        self.precommit = self.prompt = self.open_until = None

    async def __aenter__(self):
        self.entered.append("in")
        return self

    async def __aexit__(self, *exc):
        self.entered.append("out")

    async def run(self, seed, on_session=None):
        if seed in self.refused:
            raise SessionRefused("sandbox_capacity")
        plays = self.runs.count(seed)
        self.runs.append(seed)
        trace = f"trace-{seed}" if plays == 0 else f"trace-{seed}-{plays}"
        on_session(trace)
        if seed in self.crash:
            raise RuntimeError("the harness broke")
        if seed in self.slow:
            await asyncio.sleep(20)
        if plays < self.aborted.get(seed, 0):
            return EpisodeResult(trace, "", None, False, None, error="the sandbox episode ended aborted",
                                 final_status="aborted")
        reward = self.rewards.get(seed)
        if reward is None:
            return EpisodeResult(trace, "", None, False, None, error="box_failed")
        validator, machine = self.keys
        self.played[trace] = play_episode(validator=validator, machine=machine, precommit=self.precommit, seed=seed,
                                          session_id=f"s-{seed}", reward=reward)

        async def release():
            self.released.append(seed)

        return EpisodeResult(trace, "", self.stops.get(seed, "agent_completed"), True, reward,
                             transcript=self.played[trace][2], release=release,
                             submitted=lambda: self.submitted.append(seed), submit_by=self.submit_by)


def prove(generation, randomness):
    """A commit shaped like ``build_signed_episode_commit``'s (stub proofs, one per span chunk)."""
    spans = generation["spans"]
    model_tokens = sum(end - start for start, end in spans)
    return {"tokens": list(generation["tokens"]), "commitments": [{} for _ in generation["tokens"]],
            "proof_version": "public-group-proof/v1", "model": {"name": "model", "layer_index": -1},
            "signature": "aa", "beacon": {"randomness": randomness},
            "rollout": {"prompt_length": spans[0][0], "completion_length": len(generation["tokens"]) - spans[0][0],
                        "success": False, "total_reward": 0.0, "advantage": 0.0,
                        "token_logprobs": [-1.0] * model_tokens, "episode": generation["episode"],
                        "seed_pool": generation["seed_pool"], "service_binding": generation["service_binding"]},
            "toploc_proofs": ["AAAA"] * sum(span_chunk_count(end - start, CHUNK) for start, end in spans)}


class Validator:
    """``/submit`` and the verdict route, faked. Each send takes the next item of ``verdicts``: ``"reason"``
    or ``"reason/stage"`` is answered by a queue receipt (SUBMITTED) and recorded as that verdict after
    ``pending`` polls (until then the route shows the previous record, as the real one does for a resent
    group of the same Merkle root); ``"sync:reason"`` is answered at once (no record)."""

    def __init__(self, verdicts, pending=0, interim=False):
        self.items, self.pending, self.interim = list(verdicts), pending, interim
        self.requests, self.records, self.polls, self.waiting = [], [], [], None

    async def submit(self, request):
        self.requests.append(request)
        item = self.items.pop(0) if len(self.items) > 1 else self.items[0]
        if item.startswith("sync:"):
            reason = RejectReason(item[len("sync:"):])
            response = SimpleNamespace(accepted=reason is RejectReason.ACCEPTED, reason=reason)
            response._retry_after_seconds = 9.0 if reason is RejectReason.WINDOW_NOT_ACTIVE else None
            return response
        reason, _, stage = item.partition("/")
        accepted = reason == "accepted"
        self.waiting = [self.pending, {"merkle_root": request.merkle_root, "window_n": request.window_start,
                                       "accepted": accepted, "reason": reason, "reject_stage": stage or None,
                                       "is_final": not accepted, "ts": float(len(self.records) + 1)}]
        return SimpleNamespace(accepted=True, reason=RejectReason.SUBMITTED)

    async def verdict(self, window, merkle_root):
        self.polls.append((window, merkle_root))
        if self.waiting is not None:
            if self.waiting[0] <= 0:
                self.records.append(self.waiting[1])
                self.waiting = None
            else:
                self.waiting[0] -= 1
                if self.interim:      # an admission record not decided yet
                    return {"status": "pending", "verdict": {"accepted": False, "is_final": False,
                                                             "reason": "submitted", "ts": 0.5}}
        if not self.records:
            return {"status": "not_found", "verdict": None}
        last = self.records[-1]
        return {"status": "found" if last["is_final"] else "pending", "source": "memory", "verdict": dict(last)}


class Clock:
    """Wall clock the fake sleep advances."""

    def __init__(self, now=NOW):
        self.now = float(now)

    def __call__(self):
        return self.now


def alternating(count):
    return {seed: float(seed % 2) for seed in range(count)}


RESENT = ["worker_dropped/episode_session_busy", "worker_dropped/episode_directory",
          "worker_dropped/episode_checker_busy", "worker_dropped/episode_persist_failed",
          "worker_dropped/admission_timeout", "worker_dropped/prompt_source", "worker_dropped/admission_worker",
          "rate_limited/episode_group_in_flight", "rate_limited/episode_checks_in_flight", "sync:window_not_active",
          "sync:worker_dropped"]
FINAL = ["rate_limited/episode_rate", "rate_limited/episode_timeout", "out_of_zone/service_exploration_banned",
         "bad_schema/episode_transcript", "hash_duplicate/episode_session_reused",
         "hash_duplicate/episode_precommit_used", "precommit_expired/episode_deadline",
         "window_mismatch/episode_window", "window_mismatch/episode_window_sealed", "bad_prompt_idx/episode_unserved",
         "window_mismatch/episode_policy_stale", "bad_schema/service_contract", "out_of_zone/out_of_zone",
         "window_mismatch/window_mismatch", "bad_prompt_idx/bad_prompt_idx", "grail_fail/proof",
         "worker_dropped/code_grader_crash", "batch_filled/admission_queue", "sync:rate_limited",
         "sync:window_mismatch", "sync:bad_prompt_idx", "sync:batch_filled"]


def test_the_resent_stages_are_the_shared_retryable_set():
    from reliquary.protocol.episode_retry import RETRYABLE_STAGES

    assert RETRYABLE_STAGES <= {item.partition("/")[2] for item in RESENT}


def test_the_single_turn_engine_leaves_signed_episode_environments_out(monkeypatch):
    from tests.unit.episode_v2_fixtures import register_episode_env
    from tests.unit.service_v2_fixtures import MATH

    register_episode_env(monkeypatch)
    math, episode = SimpleNamespace(name=MATH), SimpleNamespace(name=EPISODE)
    envs, mix = engine_module._single_turn_envs({MATH: math, EPISODE: episode}, [(MATH, 3), (EPISODE, 1)])
    assert envs == {MATH: math} and mix == [(MATH, 3)]
    with pytest.raises(ValueError, match="no single-turn environment"):
        engine_module._single_turn_envs({EPISODE: episode}, [(EPISODE, 1)])
    # The engine filters at construction; mining a window never meets a signed-episode env.
    init = inspect.getsource(engine_module.MiningEngine.__init__)
    assert init.count("_single_turn_envs(") == 2 and init.index("_single_turn_envs(") < init.index("self._cooldown_per_env")
    assert "_single_turn_mined_spec" not in inspect.getsource(engine_module)


# --- over-generation with the real RL runner: only admissible episodes count toward M -------------------------
