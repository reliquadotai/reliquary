import asyncio
import json
import threading
import time

from reliquary.customer_env.prefetch import PARALLEL, PrefetchedRows, prefetched
from reliquary.customer_env.remote import RewardInfrastructureError, ScoreResult
from reliquary.customer_env.scoring import CustomerScorer
from reliquary.eval.grading import MALFORMED, JobRows

ENV = "customer:acct/my-env@" + "a" * 64
REF = json.dumps({"key": "k", "prompt_sha256": "b" * 64})


class Client:
    def __init__(self):
        self.calls, self.now, self.most, self.lock = [], 0, 0, threading.Lock()

    def score(self, items):
        with self.lock:
            self.now += 1
            self.most = max(self.most, self.now)
            self.calls += [i["answer"] for i in items]
            first = self.calls.count(items[0]["answer"]) == 1
        time.sleep(0.01)
        with self.lock:
            self.now -= 1
        if items[0]["answer"] == "down" and first:
            raise RewardInfrastructureError("reward_host_unreachable")
        return [ScoreResult(None, "timeout") if i["answer"] == "bad" else ScoreResult(0.0) for i in items]

    def close(self):
        pass


class Rows:
    hotkeys = {"hk"}

    def __init__(self, rows):
        self.rows = rows

    async def __aiter__(self):
        for row in self.rows:
            yield row


def test_replies_are_scored_together_in_order_and_asked_once():
    client = Client()
    scorer = CustomerScorer(lambda e: "img", lambda image: client)
    answers = [f"a{i}" for i in range(100)] + ["down", "bad"]
    given = [{"problem_id": "p", "sample_index": i, "completion": f"<think>x</think>{a}"} for i, a in enumerate(answers)]
    given += [{"problem_id": "elsewhere", "sample_index": 0, "completion": "z"}, MALFORMED]
    rows = PrefetchedRows(Rows(given), {"p": {"grader": ENV, "reference": REF}}, scorer, thinking=True)

    async def read():
        return [row async for row in rows]

    assert asyncio.run(read()) == given
    assert 1 < client.most <= PARALLEL and rows.hotkeys == {"hk"}
    asked = len(client.calls)
    assert asked == len(answers)
    # A zero is a score like another: kept, not asked again.
    assert [scorer.score(ENV, REF, a) for a in answers[:100]] == [(0.0, "")] * 100
    assert len(client.calls) == asked
    # What had no score ahead is asked again by the grading.
    assert scorer.score(ENV, REF, "down") == (0.0, "")
    assert scorer.score(ENV, REF, "bad") == (None, "customer_grader: timeout")


def test_only_a_customer_envs_rows_are_wrapped():
    rows = JobRows.__new__(JobRows)
    scorer = object()
    math = {"s": ({}, [{"problem_id": "p", "grader": "boxed_math_v1", "reference": "1"}])}
    ours = {"s": ({}, [{"problem_id": "p", "grader": ENV, "reference": REF}])}
    assert prefetched(rows, math, thinking=False, scorer=scorer) is rows
    assert prefetched(None, ours, thinking=False, scorer=scorer) is None
    assert isinstance(prefetched(rows, ours, thinking=False, scorer=scorer), PrefetchedRows)
