"""The sample jobs of a ``tinker:<base>`` task: a Tinker gateway's ``sample`` calls, served by miners.

One job is one ``sample`` call (n sequences of one prompt, one adapter export). The gateway submits it and waits for
its result; a miner leases jobs, generates under the forced draw keyed by the job's nonce, and submits tokens. The
board checks only the shape of a submission: the tokens are verified later, inside the training forward that uses
them (the gateway's sample registry), and the miner is paid from that verdict.

* **Draw:** ``nonce`` (lowercase hex) keys the lease draw of ``protocol.rl_draw``, with ``prompt_idx`` 0,
  checkpoint 0 and the sequence's index as the rollout index. The nonce is the gateway's (it binds the job to a
  secret only the gateway holds), so a re-leased job draws the same tokens: a refused or expired lease costs latency,
  never bias.
* **Leases:** a miner asks for up to ``max_jobs`` and names the adapters it holds: jobs on those come first (no
  download), then the oldest. A lease not submitted within ``lease_s`` plus the job's ``max_tokens`` at
  ``LEASE_TOKENS_PER_S`` (a long generation gets the time to finish) goes back to the queue, and the miner that let
  it expire is not given that job again. A lease holds at most ``LEASE_MAX_SAMPLES`` sequences (one vLLM batch at
  its default ``max_num_seqs``), whatever ``max_jobs`` asks: past it a GPU needs a second pass and misses the lease.
* **Results** wait in memory until the gateway reads them, at most ``result_ttl_s``.
"""
from __future__ import annotations

import asyncio
import re
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

_HEX = re.compile(r"^[0-9a-f]{16,128}$")
LEASE_TOKENS_PER_S = 8.0       # the slowest decode a lease allows for (one sequence of a full batch, with an adapter)
LEASE_MAX_SAMPLES = 256        # sequences in one lease: a miner's batch


class JobError(ValueError):
    """A request the board refuses (the caller's mistake, never a server fault)."""


@dataclass(frozen=True)
class Adapter:
    """An exported LoRA adapter the miners fetch: content hash and where to get it (a signed URL)."""
    sha256: str
    url: str
    rank: int = 32


@dataclass
class SampleJob:
    job_id: str
    prompt_tokens: tuple[int, ...]
    num_samples: int
    max_tokens: int
    temperature: float
    stop: tuple
    adapter: Adapter | None
    nonce: str
    created: float = 0.0
    leased_by: str | None = None
    lease_expires: float = 0.0
    refused_by: set[str] = field(default_factory=set)
    attempts: int = 0

    def lease_view(self) -> dict:
        """What a miner needs to generate it."""
        return {
            "job_id": self.job_id,
            "prompt_tokens": list(self.prompt_tokens),
            "num_samples": self.num_samples,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "stop": list(self.stop),
            "adapter": None if self.adapter is None else {
                "sha256": self.adapter.sha256, "url": self.adapter.url, "rank": self.adapter.rank},
            "nonce": self.nonce,
            "lease_expires": self.lease_expires,
        }


@dataclass
class JobResult:
    job_id: str
    miner: str
    sequences: list[dict]
    finished: float


class JobBoard:
    def __init__(self, *, vocab_size: int, lease_s: float = 60.0, result_ttl_s: float = 600.0,
                 max_queued: int = 100_000, max_attempts: int = 5,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.vocab_size = vocab_size
        self.lease_s = lease_s
        self.result_ttl_s = result_ttl_s
        self.max_queued = max_queued
        self.max_attempts = max_attempts
        self._clock = clock
        self._jobs: OrderedDict[str, SampleJob] = OrderedDict()   # queued or leased, oldest first
        self._results: dict[str, JobResult] = {}
        self._failed: dict[str, str] = {}
        self._waiters: dict[str, asyncio.Event] = {}
        self._new_job = asyncio.Event()

    # ---- gateway side ---------------------------------------------------------------------------------------
    def submit(self, job: SampleJob) -> None:
        if job.job_id in self._jobs or job.job_id in self._results:
            return                                                   # a retried submit
        if len(self._jobs) >= self.max_queued:
            raise JobError("sample queue full")
        if not _HEX.match(job.nonce):
            raise JobError("nonce: 16-128 lowercase hex digits")
        if not 1 <= job.num_samples <= 128 or job.max_tokens < 1:
            raise JobError("num_samples in [1, 128] and max_tokens >= 1 required")
        if not job.temperature > 0:
            raise JobError("the forced draw needs a positive temperature")
        job.created = self._clock()
        self._jobs[job.job_id] = job
        self._waiters.setdefault(job.job_id, asyncio.Event())
        self._new_job.set()

    async def result(self, job_id: str, timeout_s: float) -> JobResult | str | None:
        """The job's result, its failure reason (str), or None if neither came within ``timeout_s``."""
        if job_id in self._results:
            return self._results.pop(job_id)
        if job_id in self._failed:
            return self._failed.pop(job_id)
        event = self._waiters.get(job_id)
        if event is None:
            raise JobError(f"unknown job {job_id}")
        try:
            await asyncio.wait_for(event.wait(), timeout_s)
        except TimeoutError:
            return None
        self._waiters.pop(job_id, None)
        if job_id in self._results:
            return self._results.pop(job_id)
        return self._failed.pop(job_id, None)

    def cancel(self, job_id: str) -> None:
        if self._jobs.pop(job_id, None) is not None:
            self._failed[job_id] = "cancelled"
            self._finish(job_id)

    # ---- miner side -----------------------------------------------------------------------------------------
    def lease(self, miner: str, *, max_jobs: int, adapters_held: Iterable[str] = ()) -> list[dict]:
        now = self._clock()
        self.sweep(now)
        held = set(adapters_held)
        free = [j for j in self._jobs.values() if j.leased_by is None and miner not in j.refused_by]
        free.sort(key=lambda j: (j.adapter is not None and j.adapter.sha256 not in held, j.created))
        out, samples = [], 0
        for job in free[:max(0, int(max_jobs))]:
            if out and samples + job.num_samples > LEASE_MAX_SAMPLES:
                break
            samples += job.num_samples
            job.leased_by, job.lease_expires = miner, now + self.lease_s + job.max_tokens / LEASE_TOKENS_PER_S
            job.attempts += 1
            out.append(job.lease_view())
        if not any(j.leased_by is None for j in self._jobs.values()):
            self._new_job.clear()
        return out

    async def wait_for_jobs(self, timeout_s: float) -> None:
        """Long poll: returns when a job is queued (or after ``timeout_s``)."""
        with _suppress_timeout():
            await asyncio.wait_for(self._new_job.wait(), timeout_s)

    def submit_result(self, miner: str, job_id: str, sequences: Sequence[dict]) -> JobResult:
        job = self._jobs.get(job_id)
        if job is None or job.leased_by != miner:
            raise JobError("no such lease")
        if self._clock() > job.lease_expires:
            raise JobError("lease expired")
        clean = self._check_sequences(job, sequences)
        del self._jobs[job_id]
        result = self._results[job_id] = JobResult(job_id, miner, clean, self._clock())
        self._finish(job_id)
        return result

    def _check_sequences(self, job: SampleJob, sequences: Sequence[dict]) -> list[dict]:
        if len(sequences) != job.num_samples:
            raise JobError(f"{job.num_samples} sequences expected, got {len(sequences)}")
        clean = []
        for seq in sequences:
            tokens = seq.get("tokens")
            if not isinstance(tokens, list) or not 1 <= len(tokens) <= job.max_tokens:
                raise JobError("each sequence needs 1..max_tokens tokens")
            if any(type(t) is not int or not 0 <= t < self.vocab_size for t in tokens):
                raise JobError("token ids out of the vocabulary")
            logprobs = seq.get("logprobs")
            if not isinstance(logprobs, list) or len(logprobs) != len(tokens):
                raise JobError("one logprob per token")
            stop = seq.get("stop_reason")
            if stop not in ("stop", "length"):
                raise JobError("stop_reason: 'stop' or 'length'")
            clean.append({"tokens": tokens, "logprobs": [float(x) for x in logprobs], "stop_reason": stop})
        return clean

    # ---- upkeep ---------------------------------------------------------------------------------------------
    def sweep(self, now: float | None = None) -> None:
        now = self._clock() if now is None else now
        for job in list(self._jobs.values()):
            if job.leased_by is not None and now > job.lease_expires:
                job.refused_by.add(job.leased_by)
                job.leased_by = None
                if job.attempts >= self.max_attempts:
                    del self._jobs[job.job_id]
                    self._failed[job.job_id] = "no miner completed the job"
                    self._finish(job.job_id)
                else:
                    self._new_job.set()
        for job_id, res in list(self._results.items()):
            if now - res.finished > self.result_ttl_s:
                del self._results[job_id]
                self._waiters.pop(job_id, None)

    def _finish(self, job_id: str) -> None:
        event = self._waiters.get(job_id)
        if event is not None:
            event.set()

    def stats(self) -> dict:
        leased = sum(1 for j in self._jobs.values() if j.leased_by is not None)
        return {"queued": len(self._jobs) - leased, "leased": leased, "results_waiting": len(self._results)}


class _suppress_timeout:
    def __enter__(self):
        return self

    def __exit__(self, kind, value, tb):
        return kind is not None and issubclass(kind, TimeoutError)
