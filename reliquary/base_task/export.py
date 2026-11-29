"""The base task's dataset snapshot: every record of some base jobs, graded, plus a filtered view.

Records are read through the delivery's reader (``corpus.delivery.delivery_rows_v3``: passing, not voided
submissions; a completion cut at the budget is kept and flagged). Each job's eval-set shard is read from the
local stock directory, checked against the job's prompt source, and its ``grading.jsonl`` grades the records:

* maths, and science with a boxed reference: ``boxed_math_v1`` (``orders.graders``) on the text after the
  reasoning block;
* science multiple choice: the option letter of the answer (``sources.mcq_letter``) equals the reference;
* code: ``correct`` None (``code_not_graded``). Its tests need the sandboxed grading service and a stdio judge;
  left for a later task. Its finished records go to ``ungraded.jsonl`` (deduplicated the same way) so none is
  lost until it can be graded;
* a prompt with no reference: not verifiable, ``correct`` None.

``filtered.jsonl`` keeps the finished records that are correct, if verifiable, deduplicated on the sha256 of
the output (first one wins, in job then record order). Grading never changes pay: nothing here is written back.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

SNAPSHOT_SCHEMA = "reliquary/base-snapshot/v1"
GRADED_DOMAINS = frozenset({"math", "science"})
FILTER_RULE = ("finished (not cut at the token budget); correct if verifiable; "
               "deduplicated on sha256(output), first kept")


def _thinking(job) -> bool:
    from reliquary.corpus.export import thinking_render

    return thinking_render(job)


def load_shard(stock: Path, job) -> tuple[list[dict], list[dict]]:
    """The prompt and grading rows of the shard ``job`` reads, checked against its card and source."""
    from reliquary.eval.prompt_source import eval_source_for, is_eval_source, parse_eval_source

    if not is_eval_source(getattr(job, "prompt_source", "")):
        raise ValueError(f"job {job.job_id} reads {job.prompt_source!r}, not a stock shard")
    source = parse_eval_source(job.prompt_source)
    directory = Path(stock) / source.set_id
    try:
        card = json.loads((directory / "set.json").read_text())
        prompts = (directory / "prompts.jsonl").read_bytes()
        grading = (directory / "grading.jsonl").read_bytes()
    except FileNotFoundError as exc:
        raise ValueError(f"job {job.job_id}: shard {source.set_id} is not in {stock}") from exc
    if hashlib.sha256(grading).hexdigest() != card.get("grading_sha256"):
        raise ValueError(f"shard {source.set_id}: grading.jsonl does not match its set.json")
    if eval_source_for(source.set_id, prompts, source.count).sha256 != source.sha256:
        raise ValueError(f"shard {source.set_id}: prompts.jsonl is not the one job {job.job_id} ran")
    return ([json.loads(line) for line in prompts.splitlines()],
            [json.loads(line) for line in grading.splitlines()])


def grade(grading: Mapping, output: str, *, thinking: bool) -> tuple[bool | None, str]:
    """``(correct, grader_detail)`` of one output against its shard's grading row."""
    reference = grading.get("reference")
    if reference is None:
        return None, "not_verifiable"
    if grading.get("domain") not in GRADED_DOMAINS:
        return None, f"{grading.get('domain')}_not_graded"
    from reliquary.eval.grading import answer_text, format_failed

    try:
        if reference.get("kind") == "mcq":
            from reliquary.base_task.sources import mcq_letter

            letter = mcq_letter(answer_text("text", output, thinking=thinking))
            if letter is None:
                return False, "format_failure"
            return letter == str(reference["answer"]).strip().upper(), ""
        from reliquary.orders.graders import grade_reference

        answer = answer_text("boxed", output, thinking=thinking)
        if format_failed("boxed", answer):
            return False, "format_failure"
        return grade_reference("boxed_math_v1", str(reference["answer"]), answer) >= 1.0, ""
    except Exception as exc:
        return None, f"grader_error: {type(exc).__name__}: {exc}"[:500]


async def _job_records(job, records, prompts: list[dict], grading: list[dict]):
    from reliquary.corpus.delivery import delivery_rows_v3
    from reliquary.eval.prompt_source import parse_eval_source

    set_id = parse_eval_source(job.prompt_source).set_id
    thinking = _thinking(job)
    counts: dict = {}
    async for row in delivery_rows_v3(job=job, records=records, counts=counts, set_rows=prompts):
        index = row["prompt_index"]
        if not 0 <= index < len(grading):
            raise ValueError(f"job {job.job_id}: prompt {index} is outside its shard")
        graded = grading[index]
        if graded.get("problem_id") != prompts[index].get("problem_id"):
            raise ValueError(f"shard {set_id}: grading row {index} is {graded.get('problem_id')!r}, "
                             f"not {prompts[index].get('problem_id')!r}")
        truncated = row["finish_reason"] == "length"
        correct, detail = grade(graded, row["completion"], thinking=thinking)
        yield {
            "job_id": job.job_id, "set_id": set_id,
            "problem_id": row["problem_id"], "prompt_index": index,
            "sample_index": row["sample_index"], "draw_slot": row["draw_slot"], "seed": row["seed"],
            "source": graded.get("source"), "domain": graded.get("domain"),
            "prompt_sha256": graded.get("prompt_sha256"),
            "output": row["completion"],
            "output_sha256": hashlib.sha256(row["completion"].encode()).hexdigest(),
            "prompt_tokens": row["prompt_tokens"], "completion_tokens": row["completion_tokens"],
            "finish_reason": row["finish_reason"], "truncated": truncated,
            "audited": row["audited"], "verifiable": graded.get("reference") is not None,
            "correct": correct, "grader_detail": detail,
        }


def held_for_grading(record: Mapping) -> bool:
    """A finished verifiable record no grader here can mark (code): kept aside, not dropped."""
    return (not record["truncated"] and record["verifiable"] and record["correct"] is None
            and record["grader_detail"] == "code_not_graded")


def keep(record: Mapping) -> bool:
    """Whether a record belongs in the filtered view (before dedup)."""
    if record["truncated"]:
        return False
    return record["correct"] is True if record["verifiable"] else True


async def export_snapshot(job_ids: Sequence[str], out: Path, *, stock: Path, records: Any = None,
                          read_job: Callable | None = None,
                          clock: Callable[[], float] = time.time) -> dict:
    """Write ``all.jsonl``, ``filtered.jsonl``, ``ungraded.jsonl`` and ``stats.json`` (last) into ``out``
    (absent or empty)."""
    if not job_ids:
        raise ValueError("no job to export")
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty: a snapshot is written once")
    if read_job is None:
        from reliquary.infrastructure.corpus_job_store import read_job
    if records is None:
        from reliquary.infrastructure.corpus_record_store import BucketRecordStore

        records = BucketRecordStore()
    jobs = []
    for job_id in job_ids:
        job, _ = await read_job(job_id)
        if job is None:
            raise ValueError(f"job {job_id} has no manifest")
        jobs.append((job, *load_shard(stock, job)))

    out.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    held: set[str] = set()
    totals: Counter = Counter()
    ungraded: Counter = Counter()
    domains: dict[str, Counter] = {}
    per_job = []
    with open(out / "all.jsonl", "w", encoding="utf-8") as every, \
            open(out / "filtered.jsonl", "w", encoding="utf-8") as kept, \
            open(out / "ungraded.jsonl", "w", encoding="utf-8") as aside:
        for job, prompts, grading in jobs:
            job_totals: Counter = Counter()
            async for record in _job_records(job, records, prompts, grading):
                line = json.dumps(record, ensure_ascii=False) + "\n"
                every.write(line)
                domain = domains.setdefault(str(record["domain"]), Counter())
                for counter in (totals, job_totals, domain):
                    counter["records"] += 1
                    counter["truncated"] += record["truncated"]
                    counter["verifiable"] += record["verifiable"]
                    counter["correct"] += record["correct"] is True
                    counter["incorrect"] += record["correct"] is False
                    counter["completion_tokens"] += record["completion_tokens"]
                if record["verifiable"] and record["correct"] is None:
                    ungraded[record["grader_detail"].split(":", 1)[0]] += 1
                if held_for_grading(record):
                    if record["output_sha256"] in held:
                        totals["ungraded_duplicates_dropped"] += 1
                    else:
                        held.add(record["output_sha256"])
                        aside.write(line)
                        totals["ungraded_kept"] += 1
                    continue
                if not keep(record):
                    continue
                if record["output_sha256"] in seen:
                    totals["duplicates_dropped"] += 1
                    continue
                seen.add(record["output_sha256"])
                kept.write(line)
                totals["filtered"] += 1
                domain["filtered"] += 1
            per_job.append({"job_id": job.job_id, "prompt_source": job.prompt_source,
                            "seed": getattr(job, "seed", None), **job_totals})
    stats = {
        "schema": SNAPSHOT_SCHEMA, "created_at": clock(), "filter": FILTER_RULE,
        "code_grading": "not run: code records are correct=None, finished ones in ungraded.jsonl",
        **{key: totals[key] for key in ("records", "truncated", "verifiable", "correct", "incorrect",
                                        "completion_tokens", "filtered", "duplicates_dropped",
                                        "ungraded_kept", "ungraded_duplicates_dropped")},
        "ungraded": dict(sorted(ungraded.items())),
        "domains": {d: dict(c) for d, c in sorted(domains.items())},
        "jobs": per_job,
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    return stats


__all__ = ["FILTER_RULE", "SNAPSHOT_SCHEMA", "export_snapshot", "grade", "held_for_grading", "keep",
           "load_shard"]
