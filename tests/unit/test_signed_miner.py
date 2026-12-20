"""The miner in signed-sandbox mode: a signed session request, an episode on the
machine the validator named, the transcript submitted with the tokens, and every
unsubmitted session reported."""

import asyncio
import os
from types import SimpleNamespace

import httpx
import pytest

pytest.importorskip("reliquary_sandbox.attest")

from reliquary.corpus.job import parse_job  # noqa: E402
from reliquary.corpus.signed_reasons import corpus_engagement  # noqa: E402
from reliquary.protocol.sandbox_session import SessionRefused  # noqa: E402
from tests.unit.sandbox_fixtures import NOW, claims, signer, transcript  # noqa: E402
from tests.unit.test_corpus_job_episode import _manifest  # noqa: E402
from tests.unit.test_corpus_job_signed_sandbox import ENV_PACKAGE, signed_episode  # noqa: E402

JOB = parse_job(_manifest(prompt_count=50, episode=signed_episode()))
# Real ss58 format-42 addresses (the validator normalises every hotkey to one).
HOT = "5CT5jwBEAhveEjgiSCQbkaKcKcUyF3VJ8qNXM9rXsuQyn3Kd"
VALIDATOR = "5CqTdCcXCC7kv1Nwq2sCeJUNVqxbBPXjMAUXrbhRJtrUiyPP"
OPEN_PATH = "/corpus/sandbox/sessions"


def _transcript(tmp_path, index=3, **overrides):
    values = dict(hotkey=HOT, engagement=corpus_engagement(JOB.job_id, index), index=index,
                  split=JOB.episode.env.split, env=JOB.episode.sandbox.env,
                  checkpoint=JOB.checkpoint_sha256)
    status = overrides.pop("status", "graded")
    tools = overrides.pop("tools", ("bash", "edit"))
    values.update(overrides)
    return transcript(signer(tmp_path, "v", "v1"), signer(tmp_path, "m", "k1"), claims(**values),
                      status=status, state=b"diff\n", tools=tools, env_package=ENV_PACKAGE)


def _grant(signed):
    return {"session_id": "s-1", "token": signed["token"], "gateway_url": "http://10.0.0.5:8080",
            "expires_at": NOW + 4500}


class FakeSessions:
    validator_hotkey, prefix = VALIDATOR, "/corpus"

    def __init__(self, grant=None, refuse=None, close_refusals=(), clock=None):
        self.grant, self.refuse, self.opened, self.closed = grant, refuse, [], []
        self.close_refusals = list(close_refusals)
        self.clock, self.times, self.live, self.peak = clock, [], 0, 0

    def open(self, body):
        self.opened.append(body)
        if self.clock is not None:
            self.times.append(self.clock())
        if self.refuse is not None:
            raise self.refuse
        self.live += 1
        self.peak = max(self.peak, self.live)
        return self.grant

    def close(self, session_id, body):
        self.closed.append((session_id, body))
        if self.close_refusals:
            raise self.close_refusals.pop(0)
        self.live -= 1
        # A final close of a graded transcript holds the slot (closed_graded).
        return {"state": "closed_graded" if body["reason"] == "final" else "closed"}


class FakeSandboxRunner:
    def __init__(self, signed, status="graded", state=b"diff\n", error=None, raises=None,
                 delay=0.0):
        self.transcript, self.status, self.state = signed, status, state
        self.error, self.raises, self.runs, self.delay = error, raises, [], delay

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return None

    async def run(self, *, token, prompt, on_trace=None):
        self.runs.append((token, prompt))
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.raises is not None:
            raise self.raises
        trace = SimpleNamespace(id="t-1", stop_condition="agent_completed")
        if on_trace is not None:
            on_trace(trace)
        reward = 1.0 if self.status == "graded" else None
        return SimpleNamespace(trace=trace, state=self.state, transcript=self.transcript,
                               refusals=(), error=self.error,
                               final={"body": {"status": self.status, "reward": reward,
                                               "reason": None}})


async def _run(signed, index=3, times=1):
    seen, results = [], []
    async with signed:
        for _ in range(times):
            try:
                results.append(await signed.run(index, on_session=seen.append))
            except SessionRefused as refused:
                results.append(refused)
    return (results[0] if times == 1 else results), seen


def test_a_refused_submissions_detail_is_logged_without_its_token(caplog):
    caplog.set_level("INFO", logger="reliquary.miner.corpus_miner")
    from collections import Counter

    from reliquary.miner.corpus_miner import CorpusMinerHalted, CorpusPermanentFailure, _retry

    def call():
        raise CorpusPermanentFailure("409", status=409, detail={
            "reason": "x", "token": {"signature": "SECRET-SIG"}, "more": "y" * 5000})

    with pytest.raises(CorpusMinerHalted):
        _retry(call, sleep=lambda s: None, counts=Counter(), max_consecutive_failures=1)
    assert "corpus request failed" in caplog.text           # the log is captured
    assert "SECRET-SIG" not in caplog.text and "y" * 1000 not in caplog.text


def test_a_throttled_submission_waits_its_retry_after():
    from collections import Counter

    from reliquary.miner.corpus_miner import CorpusTransientFailure, _retry

    calls, sleeps = [], []

    def call():
        calls.append(1)
        if len(calls) == 1:
            raise CorpusTransientFailure("503 sandbox_session_busy", retry_after=25.0)
        return {"reason": "accepted"}

    assert _retry(call, sleep=sleeps.append, counts=Counter(),
                  max_consecutive_failures=5) == {"reason": "accepted"}
    assert sleeps == [25.0]


def test_the_corpus_client_reads_a_throttles_retry_after():
    from reliquary.miner.corpus_miner import CorpusTransientFailure, issue_corpus_request

    def handler(request):
        return httpx.Response(503, json={"detail": "sandbox_session_busy"},
                              headers={"Retry-After": "12"})

    http = httpx.Client(base_url="http://validator", transport=httpx.MockTransport(handler))
    with pytest.raises(CorpusTransientFailure) as caught:
        issue_corpus_request(lambda: http.post("/corpus/submit", json={}))
    assert caught.value.retry_after == 12.0


TOKENIZER = os.environ.get("RELIQUARY_QWEN38_TOKENIZER")


# -- final review: I1 (named throttles), I3 (a) (close final before submitting), M1, M2 ---
