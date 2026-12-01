"""Qualifying an imported Harbor dataset as a customer version: its declarations (``harbor_images.declarations``)
and its reference solutions, checked on a sample of its tasks.

On each sampled task with a reference solution, two episodes on a local gateway (``Qualifier.episodes``):
the reference played as the agent must grade 1, and an agent that does nothing must grade 0 (a test that
passes on an untouched box measures nothing). The authors check every task in Harbor; the sample checks the
dataset in our boxes (the egress allowlist, the grading window, no live process carried into grading). The
version qualifies when at least ``PASS_RATE`` of the sample does both, and the sampled tasks that did not are
listed in its record (``prompt_set.excluded``, with why): its evaluation sets leave them out. The reference is played as Harbor's oracle agent plays it
(``reference_calls``): ``solution/`` unpacked at ``/solution`` (in chunks under the tool's argument cap),
``solve.sh`` started in the background with ``[solution].env`` and bounded by the task's agent timeout, then
waited for by short calls, each under the session's per-call timeout. The version qualifies when at least ``PASS_RATE`` of the sample
does both; the report lists every sampled task. A failure of ours (no gateway, a pull) is ``infrastructure``:
retried, never billed.

The version is ``customer:<account>/<name>@<sha256 of tasks.jsonl>``: its declarations are its content, its
record says ``format: "harbor"`` and carries the dataset's source and license.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time

from reliquary.customer_env import env_id as make_env_id
from reliquary.customer_env import parse_env_id
from reliquary.customer_env.harbor import HARBOR_IMAGE_PREFIX
from reliquary.customer_env.registry import Record, Registry, subnet_key
from reliquary.customer_env.runner import RewardInfrastructureError

logger = logging.getLogger(__name__)

SAMPLE = 20
PASS_RATE = 0.7
NOOP = "true"
CHUNK = 96 * 1024
"""base64 characters per call: under the sandbox's 120 KiB argument cap with the command around them."""
POLL_S = 150
"""How long one waiting call waits: under the bridge's default per-call timeout (180 s)."""
MAX_CALLS = 500
"""Calls of a reference episode at most: a local gateway's session allows a gateway's 512 (reliquary-sandbox
``local_gateway.DEFAULT_BUDGETS``). The waits then cover any declared agent timeout up to about 20 h."""
DEFAULT_AGENT_S = 3600.0
MAX_TASKS = 100_000


class HarborRefused(ValueError):
    """The import cannot be a version (its declarations do not read); the message says why."""


def read_declarations(body: bytes) -> list[dict]:
    tasks = []
    for number, line in enumerate(body.splitlines(), 1):
        if not line.strip():
            continue
        try:
            declared = json.loads(line)
        except ValueError:
            raise HarborRefused(f"line {number} is not JSON") from None
        if (not isinstance(declared, dict) or declared.get("format") != "harbor"
                or not str(declared.get("image", "")).startswith(HARBOR_IMAGE_PREFIX)
                or declared.get("index") != len(tasks)):
            raise HarborRefused(f"line {number} is not a Harbor declaration at its position")
        tasks.append(declared)
    if not tasks or len(tasks) > MAX_TASKS:
        raise HarborRefused(f"an import holds 1 to {MAX_TASKS} tasks")
    return tasks


def reference_calls(solution_b64: str, declared: dict) -> list[str]:
    """The bash calls that play ``solution/`` (``harbor.HarborTask.solution``) as Harbor's oracle agent does."""
    from reliquary.customer_env.harbor import SOLUTION_ENV_FILE

    calls = ["rm -rf /solution /tmp/rq-solution.b64 /tmp/rq-solve.log /tmp/rq-solve.rc && mkdir -p /solution"]
    calls += [f"printf %s '{solution_b64[i:i + CHUNK]}' >> /tmp/rq-solution.b64"
              for i in range(0, len(solution_b64), CHUNK)]
    agent_s = int(((declared.get("timeout") or {}).get("agent")) or DEFAULT_AGENT_S)
    workdir = declared.get("workdir") or "/"
    run = (f"cd {workdir} 2>/dev/null; . /solution/{SOLUTION_ENV_FILE}; export DEBIAN_FRONTEND=noninteractive; "
           f"timeout {agent_s} /solution/solve.sh > /tmp/rq-solve.log 2>&1; echo $? > /tmp/rq-solve.rc")
    calls.append("base64 -d /tmp/rq-solution.b64 | tar -xzf - -C /solution && rm -f /tmp/rq-solution.b64 && "
                 "chmod +x /solution/solve.sh && (setsid nohup bash -c " + _quote(run) + " >/dev/null 2>&1 &)")
    wait = (f"i=0; while [ ! -f /tmp/rq-solve.rc ] && [ $i -lt {POLL_S} ]; do sleep 1; i=$((i+1)); done; "
            "cat /tmp/rq-solve.rc 2>/dev/null || true")
    calls += [wait] * max(1, min(MAX_CALLS - len(calls), agent_s // POLL_S + 2))
    return calls


def _quote(text: str) -> str:
    return "'" + text.replace("'", "'\\''") + "'"


def _why(row: dict) -> str:
    """Why a sampled task is left out, for the record and the sets' cards."""
    if row["score"] is None:
        return f"qualification: {row['error']}"
    if row["score"] != 1.0:
        return f"qualification: the reference graded {row['score']}" + (f" ({row['error']})" if row["error"] else "")
    return f"qualification: an idle agent graded {row['idle_score']}"


def version_of(account: str, name: str, body: bytes) -> str:
    return str(make_env_id(account, name, hashlib.sha256(body).hexdigest()))


def sample_of(env_id: str, tasks: list[dict], solutions: dict, size: int) -> list[dict]:
    """The tasks with a reference solution, ``size`` of them, chosen by hash (the same import, the same sample)."""
    eligible = [t for t in tasks if solutions.get(t["key"])]
    return sorted(eligible, key=lambda t: hashlib.sha256(f"{env_id}|{t['key']}".encode()).hexdigest())[:size]


class HarborQualifier:
    """``episodes.run(image, declared, script, env_id=...) -> ScoreResult``; ``store.create_bytes(key, body)``."""

    def __init__(self, registry: Registry, *, episodes, store, clock=time.monotonic, sample: int = SAMPLE,
                 pass_rate: float = PASS_RATE) -> None:
        self._registry, self._episodes, self._store = registry, episodes, store
        self._clock, self._sample, self._pass_rate = clock, sample, pass_rate

    def run(self, env_id: str, body: bytes, solutions: dict) -> Record:
        try:
            return self._qualify(env_id, body, solutions)
        except RewardInfrastructureError as exc:
            return self._registry.update(env_id, status="refused", reason="infrastructure", detail=str(exc)[:500])
        except Exception as exc:  # ours
            logger.warning("harbor version %s: infrastructure failure", env_id, exc_info=True)
            return self._registry.update(env_id, status="refused", reason="infrastructure",
                                         detail=f"{type(exc).__name__}: {exc}"[:500])

    def _qualify(self, env_id: str, body: bytes, solutions: dict) -> Record:
        tasks = read_declarations(body)
        self._registry.update(env_id, status="qualifying", kind="agentic", format="harbor")
        sample = sample_of(env_id, tasks, solutions, self._sample)
        if not sample:
            return self._registry.update(env_id, status="refused", verified=False, reason="examples_failed",
                                         detail="no task has a reference solution (solution/solve.sh)")
        started = self._clock()
        report, ours = [], 0
        for declared in sample:
            try:
                gold = self._episodes.run(declared["image"], declared,
                                          reference_calls(solutions[declared["key"]], declared), env_id=env_id)
                idle = self._episodes.run(declared["image"], declared, NOOP, env_id=env_id)
            except RewardInfrastructureError as exc:
                # One task's open failing (its health check, its image) is that task's; most of the sample
                # failing so is ours, and the import is retried.
                ours += 1
                report.append({"key": declared["key"], "expected_score": 1.0, "score": None, "idle_score": None,
                               "error": f"open failed: {exc}"[:300], "passed": False})
                continue
            report.append({"key": declared["key"], "expected_score": 1.0, "score": gold.score,
                           "idle_score": idle.score, "error": gold.error or idle.error,
                           "passed": gold.score == 1.0 and idle.score == 0.0})
        if ours * 2 >= len(sample):
            raise RewardInfrastructureError(f"{ours} of {len(sample)} sampled tasks failed to open")
        seconds = self._clock() - started
        rate = sum(r["passed"] for r in report) / len(report)
        if rate < self._pass_rate:
            self._registry.update(env_id, examples=report)
            return self._registry.update(
                env_id, status="refused", verified=False, reason="examples_failed",
                detail=f"{rate:.0%} of {len(report)} sampled tasks grade their reference 1 and an idle agent 0 "
                       f"(at least {self._pass_rate:.0%} needed)")
        env = parse_env_id(env_id)
        sha = hashlib.sha256(body).hexdigest()
        excluded = {r["key"]: _why(r) for r in report if not r["passed"]}
        self._store.create_bytes(subnet_key(env, "tasks.jsonl"), body)
        final = self._registry.update(
            env_id, status="qualified", verified=True, reason=None, detail=None, uses=["eval"], examples=report,
            prompt_set={"count": len(tasks), "sha256": sha, "refused": 0, "file": "tasks.jsonl",
                        **({"excluded": excluded} if excluded else {})},
            cost={"qualification_seconds": round(seconds, 3), "scoring_ms_per_item": 0.0,
                  "episode_seconds_per_example": round(seconds / (2 * len(report)), 3)})
        self._store.create_bytes(subnet_key(env, "record.json"), json.dumps(final.execution_view(), sort_keys=True).encode())
        return final


__all__ = ["HarborQualifier", "HarborRefused", "PASS_RATE", "SAMPLE", "read_declarations", "reference_calls",
           "sample_of", "version_of"]
