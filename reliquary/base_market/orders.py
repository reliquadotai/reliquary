"""The order source: an eval or batch order of a base market as jobs on its board.

* **Jobs:** one per prompt with ``num_samples`` = the order's samples per prompt; sequence i is draw slot i (rollout
  index i of the prompt's nonce, ``draw.order_nonce``). A slot to redo goes out again in a job of its own run of
  slots (``rollout_start``), same nonce, so an honest miner draws the same tokens. Job ids are
  ``<order>:<prompt>:<issue>``, the issue counted per prompt.
* **Records:** each delivered sequence is one corpus submission in the order's record store, the shape the corpus
  path writes (cursor = draw slot), plus ``market`` for the audit (``index``: the draw slot, ``sequence``: its
  place in the board job, the ledger's index); written by ``flush``, kept in the snapshot until
  then. The source never writes pay documents.
* **Ledger:** the job's slot ledger (``corpus.slots``) is written from the source's state, so ``final_records``,
  grading and delivery read the order as a corpus job's: consumed slots per prompt, each failed verdict as
  ``<sid12>@<slot>@<hotkey>``, a slot whose issues are spent exhausted (``exhaust_slot``).
* **Redo:** a failed verdict reopens its slot, the miner refused only when it was charged (an uncharged refusal,
  e.g. an audit error or a drift, leaves the slot to the same miner), up to ``ATTEMPTS_PER_SLOT`` failed verdicts
  per slot (the ledger's bound); a job the board fails (no miner completed it) reopens its slots; a slot issued
  ``MAX_ATTEMPTS`` times is spent, and so is one whose job no eligible miner takes (``UNSERVED``, the market's
  upkeep after ``UNSERVED_SPEND_S``). A closed order's queued jobs come back uncounted.
* **Adapter URL:** minted per job when it is built (``mint_url``); a URL that lapses in the queue fails the job's
  leases, and the re-issue carries a fresh one.
* **Class:** the view's ``job_class``: ``elastic`` for eval and batch orders, ``background`` for the base task
  (``base_task.py``).
* **Scale:** a base stock shard holds tens of thousands of prompts: the prompts with a slot to do are kept in a heap
  (``pending_jobs`` reads no finished prompt) and a slot passed at its first issue is saved as one bit of its
  prompt's mask.
* **Journal:** with ``journal`` set (the market's), every change is appended as one line in the step that makes it
  (an issue, a delivery with its tokens, a verdict, a board failure), numbered; ``replay_journal`` re-applies the
  lines a snapshot does not cover, in order, so the snapshot plus its journal is the source as it last stood. The
  full snapshot is then only a compaction, off the delivery path.
"""
from __future__ import annotations

import hashlib
import heapq
import json
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from reliquary.base_market.draw import order_nonce
from reliquary.corpus.slots import ATTEMPTS_PER_SLOT, SlotLedger
from reliquary.tinker_market.jobs import Adapter, JobResult, SampleJob

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 5                 # issues of one (prompt, slot)
ADAPTER_URL_TTL_S = 6 * 3600
RECORD_SCHEMA = "reliquary/corpus-submission-record/v1"
LEDGER_SCHEMA = "reliquary/corpus-ledgers/v2"
UNCOUNTED = ("order_closed", "cancelled")   # board failures that are not the slot's attempt
UNSERVED = "no_eligible_miner"              # a board failure that spends the job's slots
UNSERVED_SPEND_S = 1800.0                   # queued this long with every live miner refused: spent

TODO, ISSUED, DELIVERED, PASSED, SPENT = "todo", "issued", "delivered", "passed", "spent"


@dataclass(frozen=True)
class CorpusJobView:
    """What the source reads of a market order's corpus job."""
    job_id: str
    prompts: Mapping[int, tuple[int, ...]]      # source index -> prompt token ids
    samples_per_prompt: int
    max_new_tokens: int
    draw: dict                                  # {kind, t, top_k, top_p, min_p}
    seed: int | None
    eos_ids: tuple[int, ...]
    kind: str                                   # "eval" | "gen"
    audit_q: float
    prompt_start: int
    prompt_count: int
    deadline_at: float
    adapter: dict | None = None                 # {"sha256", "rank"}
    judge: Any = None                           # the job's ``corpus.job.DrawJudge`` (the audit's thresholds)
    job_class: str = "elastic"                  # "background": the base task


def prompt_lines(body: bytes, sha256: str) -> dict[int, tuple[int, ...]]:
    """The intake's artifact (``{prompt_index, prompt_token_ids}`` lines), checked against its sha256."""
    if hashlib.sha256(body).hexdigest() != sha256:
        raise ValueError("prompt ids artifact: sha256 mismatch")
    out: dict[int, tuple[int, ...]] = {}
    for line in body.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        ids = row["prompt_token_ids"]
        if not isinstance(ids, list) or not ids or any(type(t) is not int or t < 0 for t in ids):
            raise ValueError(f"prompt {row.get('prompt_index')!r}: token ids required")
        out[int(row["prompt_index"])] = tuple(ids)
    return out


def job_view(spec, artifact: bytes, *, audit_q: float, job_class: str = "elastic") -> CorpusJobView:
    """A market order's view from its manifest (``corpus.job.JobSpec`` with ``market``) and prompt artifact."""
    from reliquary.eval.prompt_source import is_eval_job_id

    market, s = spec.market, spec.sampling
    if market is None:
        raise ValueError(f"job {spec.job_id} is not a market order")
    if s.draw is None or s.top_k == 1:
        raise ValueError(f"job {spec.job_id}: a market order needs a forced draw, greedy refused")
    if s.n != 1:
        raise ValueError(f"job {spec.job_id}: one completion per draw slot (n 1)")
    prompts = {p: ids for p, ids in prompt_lines(artifact, market["prompt_ids"]["sha256"]).items() if spec.owns(p)}
    if len(prompts) != spec.prompt_count:
        raise ValueError(f"job {spec.job_id}: {len(prompts)} prompts in the artifact, {spec.prompt_count} declared")
    return CorpusJobView(
        job_id=spec.job_id, prompts=prompts, samples_per_prompt=int(spec.slots_per_prompt),
        max_new_tokens=int(s.max_new_tokens),
        draw={"kind": str(s.draw), "t": float(s.temperature), "top_k": int(s.top_k), "top_p": float(s.top_p),
              "min_p": float(s.min_p)},
        seed=spec.seed, eos_ids=(int(spec.eos_token_id),), kind="eval" if is_eval_job_id(spec.job_id) else "gen",
        audit_q=float(audit_q), prompt_start=int(spec.prompt_start), prompt_count=int(spec.prompt_count),
        deadline_at=float(market["deadline_at"]), adapter=market["adapter"], judge=spec.judge, job_class=job_class)


async def load_job_view(spec, eval_store, *, audit_q: float, job_class: str = "elastic") -> CorpusJobView:
    body = await eval_store.get_bytes(spec.market["prompt_ids"]["key"])
    if body is None:
        raise ValueError(f"job {spec.job_id}: prompt ids artifact missing")
    return job_view(spec, body, audit_q=audit_q, job_class=job_class)


def is_market_order_entry(entry) -> bool:
    """A corpus order the order control leaves to its base market (intake's ``base_market`` param)."""
    return (getattr(entry, "params", None) or {}).get("base_market") is True and bool(getattr(entry, "job_id", None))


def order_task(entry, model_id: str, revision: str):
    """The market's view of a market order's registry entry (``tinker_market.task.TinkerTask``, what ``Pay`` and
    ``OrderRuntime`` read). Its deadline paces the order (``OrderSource.deadline_at``), it does not stop it."""
    from reliquary.corpus.audit_policy import AUDIT_PARAM_KEYS
    from reliquary.shared.task_registry import MECHANISM_CORPUS_GENERATION
    from reliquary.tinker_market.task import TinkerTask
    from reliquary.validator import corpus_periods as cp

    if entry.mechanism != MECHANISM_CORPUS_GENERATION or not cp.is_period_task(entry):
        raise ValueError(f"task {entry.task_id!r} is not a corpus task settled by period")
    emission = entry.params.get(cp.MAX_PRICE_EMISSION_PARAM)
    return TinkerTask(task_id=entry.task_id, job_id=entry.job_id, model_id=model_id, model_revision=revision,
                      cap=float(entry.params["cap"]), max_price=cp.max_price(entry.params),
                      audit_params={k: v for k, v in entry.params.items() if k in AUDIT_PARAM_KEYS},
                      active=entry.status == "active", admitting=entry.admission == "open",
                      emission=None if emission is None else float(emission), params=dict(entry.params))


@dataclass
class _Slot:
    status: str = TODO
    attempts: int = 0          # issues
    failures: int = 0          # failed verdicts
    refused: set = None        # hotkeys refused this slot

    def __post_init__(self):
        if self.refused is None:
            self.refused = set()


class OrderSource:
    def __init__(self, job: CorpusJobView, *, records, adapter: Adapter | None, factors, clock,
                 window_jobs: int = 64, ledgers=None, mint_url: Callable[[str], str] | None = None,
                 decode: Callable[[Sequence[int]], str] | None = None, order_id: str | None = None,
                 max_rows: int | None = None) -> None:
        self.job, self.records, self.adapter, self.factors, self.clock = job, records, adapter, factors, clock
        self.window_jobs, self.ledgers, self.mint_url, self.decode = int(window_jobs), ledgers, mint_url, decode
        self.order_id = order_id or job.job_id
        self.deadline_at = job.deadline_at
        self.max_rows = max_rows                                 # the most rows a routing reveal carries (None: any)
        self._slots: dict[tuple[int, int], _Slot] = {}
        self._issue: dict[int, int] = {}                         # prompt -> next issue number
        self._jobs: dict[str, tuple[int, list[int]]] = {}        # issued job id -> (prompt, slots)
        self._sids: dict[str, tuple[int, int, str]] = {}         # awaiting a verdict -> (prompt, slot, hotkey)
        self._consumed: dict[int, int] = {}                      # deliveries per prompt (the ledger's slots)
        self._failed: dict[int, list[tuple[str, int, str]]] = {}  # failed verdicts per prompt
        self._outbox: dict[str, dict] = {}                       # records not written yet
        self._written: dict[str, dict] = {}                      # records read back for the audit (load_written)
        self._ledger_sha: str | None = None
        self._open: list[int] = []                               # heap: prompts that may hold a slot to do
        self._opened: set[int] = set()
        self._spend_unfit()
        self._reopen_all()
        self.journal: Callable[[dict], None] | None = None       # appends one change (the market's journal)
        self._seq = 0                                            # changes made, journaled or not

    def _log(self, op: dict) -> None:
        """Journal one change before it is made: a write that raises leaves the source as it was."""
        if self.journal is not None:
            self.journal({**op, "seq": self._seq + 1})
        self._seq += 1

    # ---- jobs ----------------------------------------------------------------------------------------------
    def _slot(self, p: int, s: int) -> _Slot:
        return self._slots.setdefault((p, s), _Slot())

    def _status(self, p: int, s: int) -> str:
        slot = self._slots.get((p, s))
        return TODO if slot is None else slot.status

    def _spend_unfit(self) -> None:
        """A base task prompt whose sequences are longer than a routing reveal carries (``max_rows``) is never issued:
        its slots to do are spent. No engine could get such a sequence audited, and the shard waited on it (a
        282k-token prompt held the network's base work for 7 h on 2026-12-28)."""
        if self.max_rows is None or self.job.job_class != "background":
            return
        from reliquary.moe.routing import routing_rows

        unfit = [p for p, prompt in self.job.prompts.items()
                 if routing_rows(len(prompt), self.job.max_new_tokens) > self.max_rows]
        for p in unfit:
            for s in range(self.job.samples_per_prompt):
                slot = self._slot(p, s)
                if slot.status == TODO:
                    slot.status = SPENT
        if unfit:
            logger.warning("base market: %s: %d prompt(s) too long for a routing reveal of %d rows left out",
                           self.order_id, len(unfit), self.max_rows)

    def _reopen_all(self) -> None:
        self._open = sorted(self.job.prompts)
        self._opened = set(self._open)

    def _reopen(self, p: int) -> None:
        """``p`` holds a slot to do again."""
        if p not in self._opened:
            self._opened.add(p)
            heapq.heappush(self._open, p)

    def _has_todo(self, p: int) -> bool:
        return any(self._status(p, s) == TODO for s in range(self.job.samples_per_prompt))

    def _nonce(self, p: int) -> str:
        return order_nonce(self.job.job_id, p, self.job.seed)

    def _adapter(self) -> Adapter | None:
        a = self.adapter
        if a is None or self.mint_url is None:
            return a
        return replace(a, url=self.mint_url(a.sha256))

    def pending_jobs(self, limit: int) -> list[SampleJob]:
        """Up to ``limit`` jobs for the slots to do, prompt-major; their slots are issued."""
        out: list[SampleJob] = []
        n = self.job.samples_per_prompt
        while self._open and len(out) < limit:
            p = self._open[0]
            s = 0
            while s < n and len(out) < limit:
                if self._status(p, s) != TODO:
                    s += 1
                    continue
                run = [s]
                while run[-1] + 1 < n and self._status(p, run[-1] + 1) == TODO:
                    run.append(run[-1] + 1)
                out.append(self._issue_run(p, run))
                s = run[-1] + 1
            if not self._has_todo(p):
                heapq.heappop(self._open)
                self._opened.discard(p)
        return out

    def _issue_run(self, p: int, run: list[int]) -> SampleJob:
        job_id = self._mark_issued(p, run)
        refused: set[str] = set()
        for s in run:
            refused |= self._slots[(p, s)].refused
        return self._build(job_id, p, run, refused)

    def _mark_issued(self, p: int, run: list[int]) -> str:
        self._log({"op": "issue", "p": p, "run": list(run)})
        k = self._issue.get(p, 0)
        self._issue[p] = k + 1
        for s in run:
            slot = self._slot(p, s)
            slot.status, slot.attempts = ISSUED, slot.attempts + 1
        job_id = f"{self.order_id}:{p}:{k}"
        self._jobs[job_id] = (p, list(run))
        return job_id

    def _build(self, job_id: str, p: int, run: list[int], refused: set[str]) -> SampleJob:
        return SampleJob(job_id=job_id, prompt_tokens=tuple(self.job.prompts[p]), num_samples=len(run),
                         max_tokens=self.job.max_new_tokens, temperature=float(self.job.draw["t"]),
                         stop=tuple(self.job.eos_ids), adapter=self._adapter(), nonce=self._nonce(p),
                         refused_by=refused, order_id=self.order_id, job_class=self.job.job_class,
                         draw=dict(self.job.draw),
                         rollout_start=run[0])

    def outstanding(self) -> set[str]:
        return set(self._jobs)

    def job_of(self, job_id: str) -> SampleJob | None:
        """An issued job as it was built (a restart's replay of a result the board kept)."""
        found = self._jobs.get(job_id)
        return None if found is None else self._build(job_id, found[0], found[1], set())

    def on_job_failed(self, job: SampleJob, reason: str) -> None:
        """The board gave the job up (``reason``): its slots reopen; a closed order's uncounted."""
        found = self._jobs.get(job.job_id)
        if found is None:
            return
        self._log({"op": "failed", "job": job.job_id, "refused": sorted(job.refused_by), "reason": reason})
        del self._jobs[job.job_id]
        p, run = found
        for s in run:
            slot = self._slot(p, s)
            if slot.status != ISSUED:
                continue
            if reason in UNCOUNTED:
                slot.attempts = max(0, slot.attempts - 1)
            else:
                slot.refused |= set(job.refused_by)
            slot.status = SPENT if slot.attempts >= MAX_ATTEMPTS or reason == UNSERVED else TODO
            if slot.status == TODO:
                self._reopen(p)

    # ---- deliveries and verdicts -----------------------------------------------------------------------------
    def on_delivered(self, job: SampleJob | None, result) -> list[str]:
        """One submission record per sequence (queued for ``flush``); their submission ids."""
        found = self._jobs.get(result.job_id)
        if found is None:
            return []
        self._log({"op": "delivered", "job": result.job_id, "miner": result.miner, "finished": float(result.finished),
                   "tokens": [[int(t) for t in seq["tokens"]] for seq in result.sequences]})
        del self._jobs[result.job_id]
        p, run = found
        sids = []
        adapter = self.adapter.sha256 if self.adapter is not None else None
        nonce = self._nonce(p)
        offset = int(getattr(job, "draw_offset", 0) or 0)
        for k, (s, seq) in enumerate(zip(run, result.sequences)):
            tokens = [int(t) for t in seq["tokens"]]
            sid = hashlib.sha256(f"{result.job_id}|{s}|{result.miner}".encode()).hexdigest()
            slot = self._slot(p, s)
            slot.status = DELIVERED
            self._consumed[p] = self._consumed.get(p, 0) + 1
            self._sids[sid] = (p, s, result.miner)
            text = self.decode(tokens) if self.decode is not None else ""
            self._outbox[sid] = {
                "schema": RECORD_SCHEMA, "submission_id": sid, "job_id": self.job.job_id, "hotkey": result.miner,
                "cursor": s, "prompt_index": p, "rendered_prompt": "", "received_at": float(result.finished),
                "token_count": len(tokens), "completions": [{"tokens": tokens, "text": text, "proofs": []}],
                "market": {"job_id": result.job_id, "index": s, "sequence": k, "nonce": nonce,
                           "draw": dict(self.job.draw), "adapter_sha256": adapter,
                           **({"draw_offset": offset} if offset else {})}}
            sids.append(sid)
        return sids

    def awaiting(self) -> dict[str, tuple[int, int, str]]:
        """Submissions awaiting a verdict: sid -> (prompt, slot, hotkey)."""
        return dict(self._sids)

    def record(self, sid: str) -> dict | None:
        """A submission's record: not written yet, or read back once by ``load_written``."""
        found = self._outbox.get(sid)
        return found if found is not None else self._written.pop(sid, None)

    async def load_written(self, holds) -> int:
        """At attach: the records of awaiting submissions the audit does not hold (``holds``) that were already
        written, read back so it can take them again. Returns how many were found."""
        from reliquary.tinker_market.ledger import bounded_gather, raise_first

        async def read(sid: str) -> None:
            record = await self.records.read_submission(self.job.job_id, sid)
            if record is not None:
                self._written[sid] = record

        lost = [sid for sid in self._sids if sid not in self._outbox and not holds(sid)]
        raise_first(await bounded_gather(lost, read))
        return len(self._written)

    def submission(self, sid: str) -> tuple[int, int, str] | None:
        """(prompt, slot, hotkey) of a submission awaiting its verdict."""
        return self._sids.get(sid)

    def on_verdict(self, sid: str, passed: bool, *, charged: bool = True) -> None:
        """A verdict; a failed one reopens its slot, the miner refused only when ``charged``."""
        found = self._sids.get(sid)
        if found is None:
            return
        self._log({"op": "verdict", "sid": sid, "passed": bool(passed), "charged": bool(charged)})
        del self._sids[sid]
        p, s, hotkey = found
        slot = self._slot(p, s)
        if passed:
            slot.status = PASSED
            return
        slot.failures += 1
        if charged:
            slot.refused.add(hotkey)
        self._failed.setdefault(p, []).append((sid, s, hotkey))
        slot.status = SPENT if slot.failures >= ATTEMPTS_PER_SLOT or slot.attempts >= MAX_ATTEMPTS else TODO
        if slot.status == TODO:
            self._reopen(p)

    # ---- progress --------------------------------------------------------------------------------------------
    def _slot_units(self, p: int) -> float:
        n = len(self.job.prompts[p])
        if self.factors is None:
            return float(n + self.job.max_new_tokens)
        from reliquary.base_market.work import expected_units

        return float(expected_units(self.factors, n, self.job.max_new_tokens, 1, n))

    def progress(self) -> dict:
        n = self.job.samples_per_prompt
        done, remaining = 0, 0.0
        for p in self.job.prompts:
            for s in range(n):
                status = self._status(p, s)
                if status == PASSED:
                    done += 1
                elif status in (TODO, ISSUED):
                    remaining += self._slot_units(p)
        return {"done": done, "needed": len(self.job.prompts) * n, "remaining_units": remaining}

    def work(self, mean_tokens: float, prompt_share: float) -> tuple[float, float]:
        """The work (``work.effort``) left to deliver, and that of the whole order, with sequences of
        ``mean_tokens``."""
        out, n, left, whole = min(float(self.job.max_new_tokens), mean_tokens), self.job.samples_per_prompt, 0.0, 0.0
        for p, prompt in self.job.prompts.items():
            effort = out + prompt_share * len(prompt) / n
            whole += n * effort
            left += effort * sum(self._status(p, s) in (TODO, ISSUED) for s in range(n))
        return left, whole

    def to_issue(self) -> bool:
        """A slot is left to do: a job of the order may still be queued."""
        return any(self._has_todo(p) for p in self._open)

    @property
    def complete(self) -> bool:
        """Every slot passed or spent."""
        if self._jobs or self._sids or any(self._has_todo(p) for p in self._open):
            return False
        n = self.job.samples_per_prompt
        return all(self._status(p, s) in (PASSED, SPENT) for p in self.job.prompts for s in range(n))

    def drained(self) -> bool:
        """Complete, every verdict taken and every record written: nothing of the order is left here."""
        return not self._outbox and self.complete

    def quiet(self) -> bool:
        """Nothing issued, awaiting a verdict or unwritten: what a retired order, complete or not, ends at."""
        return not self._outbox and not self._jobs and not self._sids

    def status_counts(self) -> dict:
        """The order's counts in the order control's job status form: prompts full (each slot passed or spent),
        complete (each slot passed), exhausted (full, a slot spent); sequences delivered; verdicts taken."""
        n = self.job.samples_per_prompt
        complete = exhausted = passed = 0
        for p in self.job.prompts:
            states = [self._status(p, s) for s in range(n)]
            passed += states.count(PASSED)
            if all(x == PASSED for x in states):
                complete += 1
            elif all(x in (PASSED, SPENT) for x in states):
                exhausted += 1
        failed = sum(len(fails) for fails in self._failed.values())
        return {"prompts_full": complete + exhausted, "prompts_complete": complete, "prompts_exhausted": exhausted,
                "submissions_accepted": sum(self._consumed.values()), "audited": passed + failed, "passed": passed,
                "complete": self.complete}

    # ---- the job's ledger and records --------------------------------------------------------------------------
    def ledger_snapshot(self) -> dict:
        """The corpus slot ledger of the order's state (``corpus_service.ledger_snapshot``'s v2 form)."""
        j = self.job
        ledger = SlotLedger(j.prompt_count, j.samples_per_prompt, prompt_start=j.prompt_start)
        for p, fails in self._failed.items():
            for sid, s, hotkey in fails:
                ledger.record_failure(p, sid, slot=s, hotkey=hotkey)
        for (p, s), slot in self._slots.items():
            if slot.status == SPENT and slot.failures < ATTEMPTS_PER_SLOT:
                ledger.exhaust_slot(p, s)
        snap: dict[str, Any] = {"schema": LEDGER_SCHEMA,
                                "slots": {str(p): c for p, c in sorted(self._consumed.items())},
                                "cursors": {}, "seen_pending": [], "seen_segments": []}
        failed = ledger.failed_snapshot()
        if failed:
            snap["failed"] = {str(p): ids for p, ids in sorted(failed.items())}
        return snap

    async def flush(self) -> int:
        """Writes the queued records, then the job's ledger when it changed; the records written."""
        from reliquary.tinker_market.ledger import bounded_gather, raise_first

        async def write(pair) -> bool:
            sid, record = pair
            created = await self.records.write_submission(self.job.job_id, sid, record)
            self._outbox.pop(sid, None)
            return bool(created)

        results = await bounded_gather(list(self._outbox.items()), write)
        raise_first(results)                        # a failed record stays queued, written at the next flush
        written = sum(1 for r in results if r is True)
        if self.ledgers is not None:
            snap = self.ledger_snapshot()
            sha = hashlib.sha256(json.dumps(snap, sort_keys=True).encode()).hexdigest()
            if sha != self._ledger_sha:
                _, etag = await self.ledgers.read_ledgers(self.job.job_id)
                await self.ledgers.write_ledgers(self.job.job_id, snap, etag)
                self._ledger_sha = sha
        return written

    # ---- state -----------------------------------------------------------------------------------------------
    def snapshot(self) -> dict:
        slots: dict[str, list] = {}
        passed: dict[int, int] = {}                 # prompt -> mask of its slots passed at their first issue
        for (p, s), v in self._slots.items():
            if v.status == PASSED and v.attempts == 1 and not v.failures and not v.refused:
                passed[p] = passed.get(p, 0) | (1 << s)
            else:
                slots[f"{p}:{s}"] = [v.status, v.attempts, v.failures, sorted(v.refused)]
        return {
            "slots": slots, "passed": {str(p): m for p, m in passed.items()},
            "issue": {str(p): k for p, k in self._issue.items()},
            "jobs": {j: [p, run] for j, (p, run) in self._jobs.items()},
            "sids": {sid: list(v) for sid, v in self._sids.items()},
            "consumed": {str(p): c for p, c in self._consumed.items()},
            "failed": {str(p): [list(f) for f in fails] for p, fails in self._failed.items()},
            "outbox": dict(self._outbox), "ledger_sha": self._ledger_sha, "journal_seq": self._seq}

    def restore(self, doc: Mapping) -> None:
        self._slots = {}
        for key, (status, attempts, failures, refused) in (doc.get("slots") or {}).items():
            p, s = key.split(":")
            self._slots[(int(p), int(s))] = _Slot(str(status), int(attempts), int(failures), set(refused))
        for p, mask in (doc.get("passed") or {}).items():
            mask, s = int(mask), 0
            while mask:
                if mask & 1:
                    self._slots[(int(p), s)] = _Slot(PASSED, 1, 0)
                mask, s = mask >> 1, s + 1
        self._issue = {int(p): int(k) for p, k in (doc.get("issue") or {}).items()}
        self._jobs = {j: (int(p), [int(s) for s in run]) for j, (p, run) in (doc.get("jobs") or {}).items()}
        self._sids = {sid: (int(p), int(s), str(hk)) for sid, (p, s, hk) in (doc.get("sids") or {}).items()}
        self._consumed = {int(p): int(c) for p, c in (doc.get("consumed") or {}).items()}
        self._failed = {int(p): [(str(a), int(b), str(c)) for a, b, c in fails]
                        for p, fails in (doc.get("failed") or {}).items()}
        self._outbox = dict(doc.get("outbox") or {})
        self._ledger_sha = doc.get("ledger_sha")
        self._seq = int(doc.get("journal_seq") or 0)
        self._spend_unfit()
        self._reopen_all()

    def replay(self, op: Mapping) -> None:
        """Re-apply one journaled change (``journal`` unset: nothing is journaled again)."""
        kind = op["op"]
        if kind == "issue":
            self._mark_issued(int(op["p"]), [int(s) for s in op["run"]])
        elif kind == "delivered":
            sequences = [{"tokens": tokens} for tokens in op["tokens"]]
            self.on_delivered(self.job_of(op["job"]), JobResult(op["job"], op["miner"], sequences, op["finished"]))
        elif kind == "verdict":
            self.on_verdict(op["sid"], op["passed"], charged=op["charged"])
        elif kind == "failed":
            job = SampleJob(op["job"], (), 1, 1, 1.0, (), None, "", refused_by=set(op["refused"]))
            self.on_job_failed(job, op["reason"])
        else:
            raise ValueError(f"journal: unknown change {kind!r}")
        self._seq = int(op["seq"])


def replay_journal(source, lines) -> int:
    """Re-apply the journal ``lines`` (JSON, numbered) past the source's own count, in order. Only the last line may
    be torn (a crash mid-write): it is ignored; a broken line with a valid one after it is an error (ValueError),
    and nothing after it is applied. Returns how many were applied."""
    applied, broken = 0, None
    for n, line in enumerate(lines):
        if not line.strip():
            continue
        if broken is not None:
            raise ValueError(f"journal: broken line {broken} is not the last")
        try:
            op = json.loads(line)
        except ValueError:
            broken = n
            continue
        if int(op["seq"]) <= source._seq:
            continue
        if int(op["seq"]) != source._seq + 1:
            raise ValueError(f"journal: change {op['seq']} after {source._seq}")
        source.replay(op)
        applied += 1
    return applied
