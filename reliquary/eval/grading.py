"""Grading an evaluation order on the admin host, and its report.

The pod's completions are read from the platform bucket; the problems' source
rows come from the private ``grading.jsonl`` in the subnet bucket. Each row is
scored as admission scores it (``reward_scorer``: code goes to the sandboxed
grading service, never to the package's own runner) or flagged: a grader crash
is ``score=None`` with its ``grader_detail``, never a silent 0.

Each problem is expected to have exactly ``samples_per_set[set_id]`` samples,
indexed ``0..samples-1``. The headline pass@k counts a missing or ungraded
sample as a failure; the variant that leaves them out is shown beside it.

Written under ``evaluations/{eval_id}/`` (never ``deliveries/``, the corpus
exports' namespace): ``graded.parquet``, ``report.json``, then
``manifest.json``, whose presence makes the grading final.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import re
import shutil
import tempfile
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from reliquary.eval.metrics import bootstrap_mean_ci, pass_at_k, report_ks
from reliquary.eval.prompt_source import REFERENCE_INTERACTIONS
from reliquary.eval.sets import open_source, prompt_sha256, validated_set_id
from reliquary.eval.storage import subnet_key
from reliquary.eval.protocol import digest, public_taskset, validate_request, validate_set
from reliquary.infrastructure.corpus_record_store import EPISODE_SLOT

logger = logging.getLogger(__name__)

REPORT_SCHEMA = "reliquary/eval-report/v2"
EVALUATION_PREFIX = "evaluations"
BOOTSTRAP_SEED = 0
BATCH_ROWS = 512
MAX_COMPLETION_KEYS = 10_000
MAX_SAMPLES = 1024
_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/=-]{0,511}$")
_FENCE_RE = re.compile(r"(?s)(```|~~~)[^\n]*\n.*?\1")
GRADED_COLUMNS = ("env", "set_id", "problem_id", "sample_index", "completion", "tokens",
                  "finish_reason", "correct", "score", "grader_detail", "turns", "tool_calls", "transcript_tokens",
                  "episode_stop_reason")


class SetUnknown(LookupError):
    """A set id the subnet bucket does not hold."""


class GradeRequestError(ValueError):
    """A grade request that can never succeed as sent."""


class SandboxUnavailable(RuntimeError):
    """A code set cannot be graded on this host: the grading service is absent."""


def evaluation_prefix(eval_id: str) -> str:
    return f"{EVALUATION_PREFIX}/{eval_id}"


def request_digest(set_ids: Sequence[str], completion_keys: Sequence[str],
                   problems_per_set: Mapping[str, int],
                   samples_per_set: Mapping[str, int], job_id: str | None = None,
                   service_contract_sha256: str | None = None) -> str:
    """What makes two grade calls the same grading."""
    body = {"set_ids": list(set_ids), "completion_keys": list(completion_keys),
            "problems_per_set": {k: int(v) for k, v in sorted(problems_per_set.items())},
            "samples_per_set": {k: int(v) for k, v in sorted(samples_per_set.items())}}
    if job_id is not None:
        # Only when set, so an uploads grading hashes as it always did.
        body["job_id"] = job_id
    if service_contract_sha256 is not None:
        body["service_contract_sha256"] = service_contract_sha256
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def validated_completion_keys(keys: Sequence[str]) -> list[str]:
    if not keys or len(keys) > MAX_COMPLETION_KEYS:
        raise GradeRequestError(f"between 1 and {MAX_COMPLETION_KEYS} completion keys")
    for key in keys:
        if not isinstance(key, str) or not _KEY_RE.fullmatch(key) or ".." in key:
            raise GradeRequestError(f"completion key {key!r} is not a bucket key")
    if len(set(keys)) != len(keys):
        raise GradeRequestError("a completion key is listed twice")
    return list(keys)


def _count(value: Any, *, low: int, high: int, what: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not low <= value <= high:
        raise GradeRequestError(f"{what} must be in [{low}, {high}], got {value!r}")
    return value


async def load_sets(set_ids: Sequence[str], problems_per_set: Mapping[str, int],
                    samples_per_set: Mapping[str, int], *,
                    subnet) -> dict[str, tuple[dict, list[dict]]]:
    """Each set's card and its first ``problems_per_set[set_id]`` grading rows,
    from the subnet bucket; ``SetUnknown`` for a set it does not hold."""
    if not set_ids:
        raise GradeRequestError("no set ids")
    if (len(set(set_ids)) != len(set_ids) or set(problems_per_set) != set(set_ids)
            or set(samples_per_set) != set(set_ids)):
        raise GradeRequestError("problems_per_set and samples_per_set must name each set once")
    loaded = {}
    for set_id in set_ids:
        try:
            validated_set_id(set_id)
        except ValueError as exc:
            raise SetUnknown(set_id) from exc
        card_body = await subnet.get_bytes(subnet_key(set_id, "set.json"))
        grading_body = await subnet.get_bytes(subnet_key(set_id, "grading.jsonl"))
        if card_body is None or grading_body is None:
            raise SetUnknown(set_id)
        card = json.loads(card_body)
        try:
            validate_set(card, current_grader=True)
        except ValueError as exc:
            raise GradeRequestError(str(exc)) from exc
        if hashlib.sha256(grading_body).hexdigest() != card.get("grading_sha256"):
            raise RuntimeError(f"set {set_id}: grading.jsonl does not match its card")
        wanted = _count(problems_per_set[set_id], low=1, high=int(card["count"]),
                        what=f"problems_per_set[{set_id}]")
        _count(samples_per_set[set_id], low=1, high=MAX_SAMPLES,
               what=f"samples_per_set[{set_id}]")
        rows = [json.loads(line) for line in grading_body.decode().splitlines()[:wanted]]
        loaded[set_id] = (card, rows)
    return loaded


def require_gradable(sets: Mapping[str, tuple[dict, list[dict]]], *,
                     pregraded: bool = False) -> None:
    """Reference-only jobs supply their own grades; pinned episodes are replayed."""
    for set_id, (card, _) in sets.items():
        if card.get("interaction") == "signed_episode" and any(
                card.get(key) is None for key in ("protocol", "protocol_json", "protocol_sha256")):
            raise GradeRequestError(f"set {set_id} requires a frozen signed episode protocol")
        episode = card.get("interaction") in REFERENCE_INTERACTIONS
        if card.get("protocol") is not None and card.get("interaction") in {
                "episode", "signed_episode"}:
            validate_set(card)
            expected = {"episode": "telecom-episode-v1", "signed_episode": "signed-bash-v1"}
            if (card.get("source_kind") != card["interaction"]
                    or card["protocol"]["harness"].get("id") != expected[card["interaction"]]):
                raise GradeRequestError(f"set {set_id} has no supported pinned episode grader")
            episode = False
        if episode and not pregraded:
            raise GradeRequestError(f"set {set_id} holds {card['interaction']} tasks: "
                                    "grade it from its job (eval grade)")
        if pregraded and not episode:
            raise GradeRequestError(f"set {set_id} is not an episode set: its job's "
                                    "completions are graded here")


def require_sandboxes(sets: Mapping[str, tuple[dict, list[dict]]], require=None) -> None:
    """Refuse an order with a code set where the grading service is not running."""
    from reliquary.environment.registry import ENVIRONMENT_SPECS

    if require is None:
        from reliquary.corpus.export import require_code_sandbox as require
    for card, _ in sets.values():
        if card.get("source_kind") in {"verifiers", "signed_episode", "upload"}:
            # Its code runs, if at all, in the task's own Docker box.
            continue
        if card.get("interaction") in REFERENCE_INTERACTIONS:
            # Graded by the job's own grader (`require_gradable`): nothing runs here.
            continue
        try:
            require(ENVIRONMENT_SPECS[card["source"]])
        except ValueError as exc:
            raise SandboxUnavailable(str(exc)) from exc


def answer_text(policy: str, completion: str, *, thinking: bool = False) -> str:
    """What a free-text grader reads: the part after the reasoning block. An
    unterminated block is all reasoning, so nothing is left. With thinking on,
    the chat template opens the block in the prompt itself, so a completion cut
    at its budget carries no tag at all: without a closing tag it is all
    reasoning too, never an answer."""
    if policy != "text":
        return completion
    if "</think>" in completion:
        return completion.rsplit("</think>", 1)[1]
    if thinking or "<think>" in completion:
        return ""
    return completion


def format_failed(policy: str, answer: str) -> bool:
    """The grader would find no answer to read (an approximation of each
    package's own extractor; see the rulings)."""
    if policy == "boxed":
        from reliquary.environment.openmathinstruct import _last_boxed_only_string

        return _last_boxed_only_string(answer) is None
    if policy == "fenced_python":
        return _FENCE_RE.search(answer) is None
    if policy == "json":
        from reliquary.environment.structured_output import (
            StructuredOutputError,
            extract_json_answer,
        )

        try:
            extract_json_answer(answer)
        except StructuredOutputError:
            return True
        return False
    return not answer.strip()


class _Graders:
    """One environment and its scorer per (source, split), opened on first use."""

    def __init__(self, open_environment: Callable[[str, str], Any],
                 scorer_for: Callable[[Any, Any], Callable[[dict, str], float]],
                 open_taskset: Callable[[str, dict], Any] | None = None,
                 thinking: bool = False) -> None:
        self._thinking = thinking
        self._open = open_environment
        self._scorer_for = scorer_for
        self._open_taskset = open_taskset
        self._opened: dict[tuple[str, str], tuple[Any, Callable]] = {}
        self._tasksets: dict[str, Any] = {}
        # What scored each taskset's rows here: (id, args) -> installed versions.
        self.taskset_versions: dict[str, dict] = {}
        self._child = None

    def close(self) -> None:
        if self._child is not None:
            self._child.close()

    @staticmethod
    def spec(source: str):
        from reliquary.environment.registry import ENVIRONMENT_SPECS

        return ENVIRONMENT_SPECS[source]

    def grade(self, grading: dict, completion: str,
              card: Mapping | None = None) -> tuple[float | None, str, bool]:
        """``(score, grader_detail, format_failure)``."""
        from reliquary.eval import verifiers_source

        if "grader" in grading and "source" not in grading:
            return self._grade_reference(grading, completion)
        if verifiers_source.is_verifiers_source(grading["source"]):
            return self._grade_verifiers(grading, completion, card or {})
        source, split = grading["source"], grading["split"]
        spec = self.spec(source)
        if card and card.get("protocol") and (
                card.get("environment_manifest_sha256") != spec.environment_manifest_sha256):
            return None, "grader_drift: the installed environment manifest changed", False
        answer = answer_text(spec.final_answer_policy, completion, thinking=self._thinking)
        failed_format = format_failed(spec.final_answer_policy, answer)
        try:
            key = (source, split)
            if key not in self._opened:
                environment = self._open(source, split)
                self._opened[key] = (environment, self._scorer_for(spec, environment))
            environment, score = self._opened[key]
            problem = environment.get_problem(int(grading["source_index"]))
            if prompt_sha256(problem["prompt"]) != grading["prompt_sha256"]:
                return None, "source_drift: the source row is not the frozen prompt", \
                    failed_format
            if grading.get("reference_sha256") is not None and digest(problem) != grading["reference_sha256"]:
                return None, "source_drift: the source reference changed", failed_format
            value = float(score(problem, answer))
        except Exception as exc:
            return None, f"grader_error: {type(exc).__name__}: {exc}"[:500], failed_format
        return value, "format_failure" if failed_format else "", failed_format

    def _grade_reference(self, grading: dict, completion: str) -> tuple[float | None, str, bool]:
        """A customer's row: its reference, graded by a grader of ``orders.graders``."""
        from reliquary.orders.graders import REFERENCE_GRADERS, grade_reference

        grader = REFERENCE_GRADERS.get(grading.get("grader"))
        if grader is None:
            return None, f"grader_unknown: {grading.get('grader')!r}", False
        answer = answer_text(grader.final_answer_policy, completion, thinking=self._thinking)
        failed_format = format_failed(grader.final_answer_policy, answer)
        try:
            value = grade_reference(grader.name, grading["reference"], answer)
        except Exception as exc:
            return None, f"grader_error: {type(exc).__name__}: {exc}"[:500], failed_format
        return value, "format_failure" if failed_format else "", failed_format

    def _grade_verifiers(self, grading: dict, completion: str,
                         card: Mapping) -> tuple[float | None, str, bool]:
        """A Verifiers task reads the reply as its answer, so it gets the text
        after the reasoning block: grading the reasoning would score what the
        model considered, not what it answered."""
        from reliquary.eval import verifiers_source

        answer = answer_text("text", completion, thinking=self._thinking)
        failed_format = format_failed("text", answer)
        taskset = card.get("taskset") or {}
        try:
            name = verifiers_source.taskset_id(grading["source"])
            if name != taskset.get("id"):
                raise ValueError(f"the card names taskset {taskset.get('id')!r}, not {name!r}")
            args = dict(taskset.get("args") or {})
            cache = json.dumps([name, args], sort_keys=True)
            if self._open_taskset is None:
                if self._child is None:
                    self._child = verifiers_source.ChildScorer()
                if cache not in self.taskset_versions:
                    self.taskset_versions[cache] = self._child.provenance(name, args)
                if card.get("protocol") and self.taskset_versions[cache] != taskset:
                    return None, "grader_drift: the taskset artifact changed", failed_format
                value = float(self._child.score(name, args, grading["task_key"],
                                                grading["prompt_sha256"], answer,
                                                grading.get("reference_sha256")))
            else:
                if cache not in self._tasksets:
                    self._tasksets[cache] = self._open_taskset(name, args)
                    self.taskset_versions[cache] = self._tasksets[cache].provenance()
                if card.get("protocol") and self.taskset_versions[cache] != taskset:
                    return None, "grader_drift: the taskset artifact changed", failed_format
                value = float(verifiers_source.score_answer(
                    self._tasksets[cache], grading["task_key"], grading["prompt_sha256"],
                    answer, grading.get("reference_sha256")))
        except LookupError as exc:
            if str(exc).strip("'\"") == "source_drift":
                return None, "source_drift: the task is not the frozen prompt", failed_format
            return None, f"grader_error: {type(exc).__name__}: {exc}"[:500], failed_format
        except Exception as exc:
            return None, f"grader_error: {type(exc).__name__}: {exc}"[:500], failed_format
        return value, "format_failure" if failed_format else "", failed_format


def _taskset_grading(card: Mapping, graders: "_Graders") -> dict:
    """The taskset a Verifiers set was built from and the one that scored it
    here. Pinned sets refuse artifact drift before scoring; legacy sets retain
    their original readable version diagnostics."""
    built = dict(card.get("taskset") or {})
    cache = json.dumps([built.get("id"), dict(built.get("args") or {})], sort_keys=True)
    graded = graders.taskset_versions.get(cache)
    keys = ("package_version", "verifiers_version")
    return {"taskset": public_taskset(built) if card.get("protocol") else built,
            "taskset_at_grading": public_taskset(graded) if card.get("protocol") else graded,
            "grader_version_drift": None if graded is None else any(
                built.get(k) != graded.get(k) for k in keys)}


def _graded_schema():
    import pyarrow as pa

    return pa.schema([
        ("env", pa.string()), ("set_id", pa.string()), ("problem_id", pa.string()),
        ("sample_index", pa.int32()), ("completion", pa.string()), ("tokens", pa.int32()),
        ("finish_reason", pa.string()), ("correct", pa.bool_()), ("score", pa.float64()),
        ("grader_detail", pa.string()),
        ("turns", pa.int32()), ("tool_calls", pa.int32()), ("transcript_tokens", pa.int32()),
        ("episode_stop_reason", pa.string()),
    ])


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _pass_block(problems: list[tuple[int, int]], ks: list[int], *, seed: int) -> dict:
    """pass@1 with its CI and pass@k, over ``(c, n)`` problems."""
    if not problems:
        return {"pass@1": None, "pass@k": {}}
    per_problem = [c / n for c, n in problems]
    low, high = bootstrap_mean_ci(per_problem, seed=seed)
    block: dict[str, Any] = {
        "pass@1": {"value": sum(per_problem) / len(problems), "ci95": [low, high]},
        "pass@k": {},
    }
    for k in ks:
        eligible = [(c, n) for c, n in problems if n >= k]
        if eligible:
            block["pass@k"][str(k)] = {"value": pass_at_k(eligible, k),
                                       "n_problems": len(eligible)}
    return block


def _env_report(problems: list[tuple[str, int]], per_problem: Mapping[str, list[dict]],
                counts: Mapping[str, int], *, seed: int) -> dict:
    """``problems`` is ``(problem_id, samples ordered)``."""
    conservative, graded_only, scores = [], [], []
    for problem_id, samples in problems:
        rows = per_problem.get(problem_id, ())
        graded = [r for r in rows if r["score"] is not None]
        correct = sum(1 for r in graded if r["correct"])
        # Missing and ungraded samples count as failures in the headline.
        conservative.append((correct, samples))
        if graded:
            graded_only.append((correct, len(graded)))
            scores.append(sum(r["score"] for r in graded) / len(graded))
    all_rows = [r for p, _ in problems for r in per_problem.get(p, ())]
    expected = sum(s for _, s in problems)
    graded_rows = sum(1 for r in all_rows if r["score"] is not None)
    samples = max(s for _, s in problems)
    ks = report_ks(samples)
    headline = _pass_block(conservative, ks, seed=seed)
    excluded = _pass_block(graded_only, ks, seed=seed)
    report: dict[str, Any] = {
        "n_problems": len(problems),
        "n_problems_graded": len(graded_only),
        "missing_problems": sum(1 for p, _ in problems if not per_problem.get(p)),
        "samples": samples,
        "expected_rows": expected,
        "graded_rows": graded_rows,
        "ungraded_rows": len(all_rows) - graded_rows,
        "missing_rows": expected - len(all_rows),
        "duplicate_rows": counts.get("duplicate_rows", 0),
        "out_of_range_rows": counts.get("out_of_range_rows", 0),
        "no_graded_rows": graded_rows == 0,
        **headline,
        "excluding_ungraded_and_missing": excluded,
        "mean_score": sum(scores) / len(scores) if scores else None,
        "requested_samples": expected,
        "attempted_samples": None,
        "completed_samples": len(all_rows),
        "graded_samples": graded_rows,
        "mean_turns": (sum(r["turns"] for r in all_rows) / len(all_rows)
                       if all_rows and all(r.get("turns") is not None for r in all_rows) else None),
        "tool_calls_total": (sum(r["tool_calls"] for r in all_rows)
                             if all_rows and all(r.get("tool_calls") is not None for r in all_rows) else None),
        "stop_reasons": (dict(Counter(r.get("episode_stop_reason") if r.get("turns") is not None
                                      else r["finish_reason"] for r in all_rows))
                         if all_rows and all(r.get("episode_stop_reason") if r.get("turns") is not None
                                             else r["finish_reason"] for r in all_rows) else None),
        "truncation_rate": (sum(1 for r in all_rows if r["finish_reason"] == "length")
                            / len(all_rows)) if all_rows else None,
        "format_failure_rate": (sum(1 for r in all_rows if r["format_failure"])
                                / len(all_rows)) if all_rows else None,
        "mean_completion_tokens": (sum(r["tokens"] for r in all_rows) / len(all_rows))
        if all_rows and all(r["tokens"] is not None for r in all_rows) else None,
    }
    cut = [r for r in all_rows if r.get("limit_cut")]
    if cut:
        # Counted as failures in the headline (the profile's rule); what the box held is shown apart.
        report["limit_cuts"] = {"rows": len(cut), "by_stop": dict(Counter(r["limit_cut"] for r in cut)),
                                "box_state_passed": sum(1 for r in cut if r.get("box_correct"))}
    report["complete"] = report["missing_rows"] == 0 and report["ungraded_rows"] == 0
    return report


def _excluded_bracket(card: Mapping, ordered: int, env_report: Mapping) -> dict | None:
    """A whole set built with `selection.exclude`: its pass@1 restated over the benchmark's
    full task count, with the excluded tasks all failed and all passed (the true value lies
    between). None for any other set or a partial order."""
    excluded = sorted((card.get("selection") or {}).get("exclude") or ())
    if not excluded or ordered != int(card["count"]) or not env_report.get("pass@1"):
        return None
    value, total = env_report["pass@1"]["value"], ordered + len(excluded)
    return {"benchmark_tasks": total, "excluded": excluded,
            "pass@1_excluded_failed": value * ordered / total,
            "pass@1_excluded_passed": (value * ordered + len(excluded)) / total}


def _macro(envs: Mapping[str, dict]) -> dict:
    """The mean over every ordered environment; one with no graded row counts
    as 0 (its headline is conservative) and is named."""
    common = set.intersection(*(set(r["pass@k"]) for r in envs.values()))
    return {
        "envs": len(envs),
        "envs_without_graded_rows": sorted(e for e, r in envs.items() if r["no_graded_rows"]),
        "pass@1": sum(r["pass@1"]["value"] for r in envs.values()) / len(envs),
        "pass@k": {k: sum(r["pass@k"][k]["value"] for r in envs.values()) / len(envs)
                   for k in sorted(common, key=int)},
    }


def _reliquary_version() -> str:
    try:
        from importlib.metadata import version

        return version("reliquary")
    except Exception:
        return "unknown"


def _default_scorer(spec, environment):
    from reliquary.corpus.export import reward_scorer

    return reward_scorer(spec, environment)


MALFORMED = object()


async def upload_rows(platform, keys: Sequence[str], directory: Path):
    """The pod's completion lines, file by file; ``MALFORMED`` for a bad line."""
    for key in keys:
        local = directory / "completions.jsonl"
        if not await platform.get_file(key, local):
            raise GradeRequestError(f"completion key {key!r} does not exist")
        with open(local, encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    yield json.loads(line)
                except ValueError:
                    yield MALFORMED
        local.unlink()


READ_CONCURRENCY = 16


async def collect_job_records(job, records, *, concurrency: int = READ_CONCURRENCY,
                              include_generation_status: bool = False) -> dict:
    """An eval job's verdicts and passing (not voided) records, read
    ``concurrency`` at a time: ``{"passing": [(sid, record)], "verdicts",
    "audited", "samples_by_prompt"}``. Read through the delivery's reader
    (``corpus.delivery.passing_batches``): a grading and a delivery of one job
    hold the same submissions."""
    from reliquary.corpus.delivery import passing_batches

    verdicts: list[dict] = []
    kept: list[tuple[str, dict, dict]] = []
    async for batch in passing_batches(job=job, records=records, counts={}, concurrency=concurrency,
                                       on_verdict=lambda _sid, verdict: verdicts.append(verdict)):
        kept.extend(batch)
    passing = [(sid, record) for sid, _, record in kept]
    samples: Counter = Counter()
    for _, record in passing:
        samples[int(record["prompt_index"])] += len(record["completions"])
    result = {"passing": passing, "verdicts": len(verdicts),
              "audited": sum(1 for v in verdicts if v.get("audited")),
              "samples_by_prompt": dict(samples)}
    if include_generation_status:
        result.update(_generation_status([v for _, v, _ in kept], verdicts))
    return result


def _generation_status(passed: list[dict], verdicts: list[dict]) -> dict:
    """``generation_status`` and ``generation_verified`` of a job whose
    contributing (passing, kept) verdicts are ``passed`` among ``verdicts``."""
    # A verdict with no ``audited`` key predates sampled audits: it counts as audited.
    def audited(v):
        return v.get("audited", True) is True

    contributing = {v.get("hotkey") for v in passed}
    tainted = {v.get("hotkey") for v in verdicts
               if (not v.get("passed") and audited(v)) or v.get("reason") == "banned"}
    if passed and all(audited(v) for v in passed):
        status = "verified"
    elif passed and not (contributing & tainted):
        status = "sampled"
    else:
        status = "unverified"
    # R11: only fully audited records prove generation. "sampled" (passing, not all audited,
    # no contributing hotkey failed) is reported but does NOT count as verified.
    return {"generation_status": status, "generation_verified": status == "verified"}


def job_complete(job, collected: dict, samples: int, slots=None) -> bool:
    """Every prompt of the job holds its passing samples, or (with the job's
    ledger ``slots``) has used every attempt and is exhausted, its missing
    samples counted as failures. Never true with nothing passing."""
    held = collected["samples_by_prompt"]
    if not held:
        return False
    return all(held.get(index, 0) >= samples
               or (slots is not None and slots.prompt_state(index) == "exhausted")
               for index in range(job.prompt_start, job.prompt_end))


def exhausted_prompts(job, collected: dict, samples: int, slots) -> list[int]:
    """The prompts short of their samples whose every attempt is used."""
    held = collected["samples_by_prompt"]
    return [index for index in range(job.prompt_start, job.prompt_end)
            if held.get(index, 0) < samples and slots.prompt_state(index) == "exhausted"]


class JobRows:
    """The completions of an eval job's passing submissions, as grade rows.

    ``prompt_index`` maps to ``problem_id`` through the set's order (row i of
    the job is line i of the set); within a problem, passing submissions in
    submission-id order and their completions in order are samples 0, 1, ...
    A voided pass (its executor quarantined) is left out like a failed one.
    """

    def __init__(self, *, job, collected: dict) -> None:
        self.job = job
        self.collected = collected
        self.hotkeys: set[str] = set()
        self.verdicts = collected["verdicts"]
        self.audited = collected["audited"]
        self.generation_verified = collected.get("generation_verified") is True
        self.generation_status = collected.get("generation_status",
                                               "verified" if self.generation_verified else "unverified")

    async def __aiter__(self):
        from reliquary.corpus.delivery import finish_reason
        from reliquary.eval.prompt_source import load_eval_rows, parse_eval_source

        rows = await asyncio.to_thread(load_eval_rows, parse_eval_source(self.job.prompt_source))
        from reliquary.corpus.job import LIMIT_STOPS

        limit_cut_fails = episode_limit_cut_fails(self.job)
        by_prompt: dict[int, list[tuple[str, dict]]] = defaultdict(list)
        for submission_id, record in self.collected["passing"]:
            by_prompt[int(record["prompt_index"])].append((submission_id, record))
        for prompt_index in sorted(by_prompt):
            if not 0 <= prompt_index < len(rows):
                yield MALFORMED
                continue
            sample = 0
            for _, record in sorted(by_prompt[prompt_index], key=lambda pair: pair[0]):
                self.hotkeys.add(record["hotkey"])
                for completion in record["completions"]:
                    tokens = completion.get("tokens") or ()
                    yield {"problem_id": rows[prompt_index]["problem_id"],
                           "sample_index": sample, "completion": completion["text"],
                           "completion_tokens": len(tokens),
                           "finish_reason": finish_reason(completion, self.job.eos_token_id)}
                    sample += 1


# What graded an episode set's samples, by the set's interaction.
EPISODE_SCHEMES = {"episode": "suite-replay", "swe": "signed-sandbox",
                   "signed_bridged": "signed-sandbox"}


def episode_score(document: Mapping) -> float | None:
    """The reward of a grade document that certifies it, else None (ungraded):
    an unreplayable, unparseable or uncertified trajectory scores nothing."""
    if document.get("status") != "ok" or document.get("replay_certified") is not True:
        return None
    try:
        reward = float(document["grade"]["reward"])
    except (KeyError, TypeError, ValueError):
        return None
    return reward if math.isfinite(reward) else None


# Session states that end a slot's episode without a row: the slot was redone.
_REDONE_STATES = frozenset({"closed", "aborted", "voided", "lapsed"})


def redone_slots(sessions: Iterable[Mapping], job_id: str,
                 problem_of: Callable[[int], str]) -> dict:
    """The sandbox sessions of an episode job that ended with no row, so their slot was played
    again (an infra end: wall time, a lost miner or gateway, a box that failed). A redo replays
    the slot's public draw (`corpus.draw_leases`): the same sample, not one more attempt. The
    reason is the machine's final status, else the session's end state."""
    by_reason: Counter = Counter()
    by_problem: dict[str, Counter] = defaultdict(Counter)
    for document in sessions:
        if document.get("job_id") != job_id or document.get("state") not in _REDONE_STATES:
            continue
        index = document.get("prompt_index")
        if type(index) is not int:
            continue
        reason = str(document.get("fault") or document.get("closed_status") or document["state"])
        by_reason[reason] += 1
        by_problem[problem_of(index)][reason] += 1
    return {"redone": sum(by_reason.values()), "by_reason": dict(by_reason),
            "by_problem": {p: dict(c) for p, c in sorted(by_problem.items())}}


def episode_limit_cut_fails(job) -> bool:
    """Whether the job's episode (its profile, or `limit_cut_fails`) scores a run cut by a limit
    as a failure."""
    from reliquary.corpus.job import limit_cuts_fail

    episode = getattr(job, "episode", None)
    return episode is not None and limit_cuts_fail(episode)


def _first_plays(passing: list[tuple[str, int, dict | None, dict]]) -> list:
    """``passing`` with one play per slot, the first received: a market killed before it saved a delivered
    episode plays that slot again, and both pass."""
    first: dict[tuple[int, int], str] = {}
    for sid, index, _, verdict in sorted(passing, key=lambda row: (float(row[3].get("received_at") or 0.0), row[0])):
        first.setdefault((index, verdict.get(EPISODE_SLOT)), sid)
    return [row for row in passing
            if row[3].get(EPISODE_SLOT) is None or first[(row[1], row[3][EPISODE_SLOT])] == row[0]]


class EpisodeJobRows:
    """The passing submissions of an episode (suite) or signed-SWE eval job,
    pre-graded from the grade documents the job's grader wrote: the latest
    regrade, else the grade. The submission records are never read, except
    the tail of a passing one (``read_submission_meta``): one that has no grade,
    to learn its row (a store without that reader reads the whole record of
    those only), and a market episode's, to learn its tokens (its verdict pays
    nobody and counts 0) and its slot. A slot that a restarted market played
    twice is one sample: its first play. Same interface as ``JobRows``: ``prompt_index`` maps to
    ``problem_id`` through the set's order, and within a problem the passing
    submissions in submission-id order are samples 0, 1, ... A voided pass,
    like a failed one, is left out (a missing sample).
    """

    def __init__(self, *, job, passing: list[tuple[str, int, dict | None, dict]],
                 verdicts: list[dict], ungraded: int) -> None:
        self.job = job
        # (submission_id, prompt_index, grade document or None, verdict)
        self._passing = passing
        self.hotkeys: set[str] = {(d or {}).get("hotkey") or v.get("hotkey")
                                  for _, _, d, v in passing}
        self.verdicts = len(verdicts)
        self.audited = sum(1 for v in verdicts if v.get("audited"))
        status = _generation_status([v for _, _, _, v in passing], verdicts)
        self.generation_verified = status["generation_verified"]
        self.generation_status = status["generation_status"]
        self.ungraded = ungraded
        samples: Counter = Counter(index for _, index, _, _ in passing)
        self.samples_by_prompt = dict(samples)

    @classmethod
    async def collect(cls, job, records, *, allow_incomplete: bool,
                      concurrency: int = READ_CONCURRENCY) -> "EpisodeJobRows":
        """Read the verdicts, the voided ids and, for each passing submission,
        its regrade else its grade. ``JobNotGradable`` when a passing
        submission has no grade, unless ``allow_incomplete`` (then it is an
        ungraded sample of its row)."""
        from reliquary.eval.job_grading import JobNotGradable

        job_id = job.job_id
        ids = list(await records.list_verdict_ids(job_id))
        lister = getattr(records, "list_voided_ids", None)
        voided = set(await lister(job_id)) if lister is not None else set()
        read_regrade = getattr(records, "read_regrade", None)
        reader = getattr(records, "read_submission_meta", None)
        gate = asyncio.Semaphore(concurrency)

        async def one(submission_id):
            async with gate:
                verdict = await records.read_verdict(job_id, submission_id)
                if not verdict or not verdict.get("passed") or submission_id in voided:
                    return submission_id, verdict, False, None
                if reader is not None and "turns" in verdict:
                    # Each turn of a market episode is paid under its own document: the output tokens an order
                    # bills are the ones its record counts.
                    meta = await reader(job_id, submission_id) or {}
                    verdict = {**verdict, EPISODE_SLOT: meta.get(EPISODE_SLOT),
                               "token_count": int(verdict.get("token_count") or meta.get("token_count") or 0)}
                document = (await read_regrade(job_id, submission_id)
                            if read_regrade is not None else None)
                if document is None:
                    document = await records.read_grade(job_id, submission_id)
                return submission_id, verdict, True, document

        read = await asyncio.gather(*(one(sid) for sid in ids))
        missing = [sid for sid, _, kept, document in read if kept and document is None]
        if missing and not allow_incomplete:
            raise JobNotGradable(
                f"job {job_id} has {len(missing)} passing submissions still ungraded "
                f"(e.g. {missing[0][:12]}): wait for its grader, or pass --allow-incomplete "
                "to count them as failures")

        async def place(submission_id):
            # Only the row of an ungraded pass is unknown: the tail says it.
            async with gate:
                if reader is not None:
                    meta = await reader(job_id, submission_id)
                    if meta is None or "prompt_index" in meta:
                        return meta
                return await records.read_submission(job_id, submission_id)

        placed = dict(zip(missing, await asyncio.gather(*(place(sid) for sid in missing))))
        passing = []
        for sid, verdict, kept, document in read:
            if not kept:
                continue
            source = document if document is not None else placed.get(sid)
            if source is None or source.get("prompt_index") is None:
                logger.warning("eval grade: passing submission %s of %s names no row; "
                               "counted missing", sid[:12], job_id)
                continue
            passing.append((sid, int(source["prompt_index"]), document, verdict))
        passing = _first_plays(passing)
        return cls(job=job, passing=passing, verdicts=[v for _, v, _, _ in read if v],
                   ungraded=len(missing))

    async def __aiter__(self):
        from reliquary.eval.prompt_source import load_eval_rows, parse_eval_source

        rows = await asyncio.to_thread(load_eval_rows, parse_eval_source(self.job.prompt_source))
        from reliquary.corpus.job import LIMIT_STOPS

        limit_cut_fails = episode_limit_cut_fails(self.job)
        by_prompt: dict[int, list[tuple[str, dict | None, dict]]] = defaultdict(list)
        for submission_id, prompt_index, document, verdict in self._passing:
            by_prompt[prompt_index].append((submission_id, document, verdict))
        for prompt_index in sorted(by_prompt):
            if not 0 <= prompt_index < len(rows):
                yield MALFORMED
                continue
            ordered = sorted(by_prompt[prompt_index], key=lambda entry: entry[0])
            row = rows[prompt_index]
            for sample, (_, document, verdict) in enumerate(ordered):
                document = document or {}
                replay = document.get("replay")
                score, status = episode_score(document), document.get("status", "ungraded")
                named = document.get("instance_id")
                if named is not None and row.get("instance_id") not in (None, named):
                    # Graded on another task than the set's row: it scores nothing here.
                    score, status = None, "task_mismatch"
                stop = document.get("stop") if isinstance(document.get("stop"), str) else None
                meta = {"status": status, "graded_success": document.get("graded_success"),
                        "instance_id": named}
                closed = document.get("closed")
                if score is not None and isinstance(closed, Mapping):
                    # The box's call or transcript budget: the model spent it; no grading ran.
                    meta = {**meta, "limit_cut": f"budget:{closed.get('reason')}", "box_reward": None,
                            "box_success": False}
                    score = 0.0
                elif score is not None and stop in LIMIT_STOPS and limit_cut_fails:
                    # The reference leaderboard scores a run that hit a limit as no submission.
                    meta = {**meta, "limit_cut": stop, "box_reward": score,
                            "box_success": meta["graded_success"], "graded_success": False}
                    score = 0.0
                yield {"problem_id": row["problem_id"], "sample_index": sample,
                       "completion": "",
                       "completion_tokens": int(verdict.get("token_count") or 0),
                       "finish_reason": stop or str((replay.get("termination_reason") or "")
                                                    if isinstance(replay, Mapping) else ""),
                       "pregraded": (score, meta)}


async def grade_evaluation(*, eval_id: str, set_ids: Sequence[str],
                           completion_keys: Sequence[str],
                           problems_per_set: Mapping[str, int],
                           samples_per_set: Mapping[str, int], platform, subnet,
                           provenance: Mapping[str, Any],
                           job_rows: "JobRows | EpisodeJobRows | None" = None,
                           open_environment: Callable[[str, str], Any] = open_source,
                           scorer_for: Callable = _default_scorer,
                           require_sandbox=None,
                           open_taskset: Callable[[str, dict], Any] | None = None,
                           work_dir: str | Path | None = None,
                           clock: Callable[[], float] = time.time,
                           bootstrap_seed: int = BOOTSTRAP_SEED,
                           service_contract=None, verify_signed=None) -> dict:
    """Grade every completion and write the evaluation; the manifest. A grading
    whose manifest exists is returned as stored. The completions are the pod's
    uploads (``completion_keys``) or an eval job's passing records (``job_rows``)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    prefix = evaluation_prefix(eval_id)
    manifest_key = f"{prefix}/manifest.json"
    stored = await platform.get_json(manifest_key)
    if stored is not None:
        if provenance.get("protocol_sha256") is not None and (
                stored.get("protocol_sha256") != provenance["protocol_sha256"]
                or stored.get("protocol_bindings") != provenance.get("protocol_bindings")):
            raise GradeRequestError("grading exists under another evaluation protocol")
        if service_contract is not None and stored.get("service_contract_sha256") != service_contract.sha256:
            raise GradeRequestError("grading exists under another service contract")
        return stored
    keys = validated_completion_keys(completion_keys) if job_rows is None else []
    sets = await load_sets(set_ids, problems_per_set, samples_per_set, subnet=subnet)
    bindings = {set_id: card.get("protocol_sha256") for set_id, (card, _) in sets.items()}
    try:
        validate_request(dict(provenance), bindings=bindings)
        if provenance.get("protocol"):
            from reliquary.eval.runner import validate_model

            validate_model(provenance.get("model"), provenance.get("revision"))
            if provenance.get("model_sha") != provenance["revision"]:
                raise ValueError("graded model does not match the frozen checkpoint")
        if provenance.get("protocol") and provenance["protocol"].get("sets") != [
                {"set_id": set_id, "env": card["env"], "problems": problems_per_set[set_id],
                 "samples": samples_per_set[set_id]} for set_id, (card, _) in sets.items()]:
            raise ValueError("request protocol selected sets changed")
    except ValueError as exc:
        raise GradeRequestError(str(exc)) from exc
    if service_contract is not None:
        from reliquary.services.mapping import validate_grading_context
        validate_grading_context(service_contract, sets, dict(provenance))
    pregraded = isinstance(job_rows, EpisodeJobRows)
    require_gradable(sets, pregraded=pregraded)
    require_sandboxes(sets, require_sandbox)
    selected: dict[str, tuple[str, dict, dict, int]] = {}
    for set_id, (card, rows) in sets.items():
        for row in rows:
            if row["problem_id"] in selected:
                raise GradeRequestError("selected sets contain a repeated problem identity")
            selected[row["problem_id"]] = (set_id, card, row, int(samples_per_set[set_id]))
    # The order's thinking mode, from the job (or the pod's provenance): it
    # decides whether a completion with no closing tag holds an answer at all.
    graders = _Graders(open_environment, scorer_for, open_taskset,
                       thinking=bool(provenance.get("thinking")))
    per_problem: dict[str, list[dict]] = defaultdict(list)
    seen: set[tuple[str, int]] = set()
    counts: Counter = Counter()
    by_env_counts: dict[str, Counter] = defaultdict(Counter)
    root = Path(work_dir) if work_dir is not None else Path(tempfile.gettempdir())
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix=f"grade-{eval_id}-", dir=root))
    graded_path = directory / "graded.parquet"
    try:
        writer = pq.ParquetWriter(str(graded_path), _graded_schema(), compression="zstd")
        try:
            batch: list[tuple[dict, tuple]] = []
            source = upload_rows(platform, keys, directory) if job_rows is None else job_rows
            async for row in source:
                try:
                    if row is MALFORMED:
                        raise TypeError("line")
                    problem_id = str(row["problem_id"])
                    sample_index = row["sample_index"]
                    if not isinstance(sample_index, int) or isinstance(sample_index, bool):
                        raise TypeError("sample_index")
                except (ValueError, KeyError, TypeError):
                    counts["malformed_rows"] += 1
                    continue
                if problem_id not in selected:
                    counts["unexpected_rows"] += 1
                    continue
                entry = selected[problem_id]
                env = entry[1]["env"]
                if not 0 <= sample_index < entry[3]:
                    by_env_counts[env]["out_of_range_rows"] += 1
                    continue
                if (problem_id, sample_index) in seen:
                    by_env_counts[env]["duplicate_rows"] += 1
                    continue
                seen.add((problem_id, sample_index))
                batch.append((row, entry))
                if len(batch) >= BATCH_ROWS:
                    await _grade_batch(batch, graders, per_problem, writer, pa,
                                       verify_signed=verify_signed, provenance=provenance, eval_id=eval_id, pregraded=pregraded)
                    batch = []
            if batch:
                await _grade_batch(batch, graders, per_problem, writer, pa,
                                   verify_signed=verify_signed, provenance=provenance, eval_id=eval_id, pregraded=pregraded)
        finally:
            writer.close()
        if job_rows is not None:
            if pregraded:
                schemes = sorted({EPISODE_SCHEMES[card["interaction"]]
                                  for card, _ in sets.values()})
                note = (f"sampling not verified: the scores are the job's own grades "
                        f"({', '.join(schemes)}); TOPLOC proves each turn was computed by "
                        "the model, not that it was sampled as the order asked")
            else:
                note = ("sampling not verified: TOPLOC proves the completions were computed "
                        "by the model, not that they were sampled as the order asked")
            from reliquary.corpus.eval_draw import EVAL_DRAW, has_draw

            # A forced-draw job's every passing sample was checked against its public draw, when every
            # submission was audited: the tokens are the ones the draw gives, whoever mined them.
            drawn = (has_draw(job_rows.job) and bool(job_rows.verdicts)
                     and job_rows.audited == job_rows.verdicts)
            if drawn:
                note = (f"sampling verified: every sample follows the job's public {EVAL_DRAW} draw "
                        "(T=1, full vocabulary), checked on the validator's forward with TOPLOC")
            provenance = {
                **dict(provenance), "generation": "sn81-miners", "job_id": job_rows.job.job_id,
                "miner_hotkeys": len(job_rows.hotkeys),
                "audited_fraction": (job_rows.audited / job_rows.verdicts
                                     if job_rows.verdicts else None),
                "sampling_verified": drawn, "note": note,
            }
        by_env: dict[str, list[tuple[str, int]]] = defaultdict(list)
        for problem_id, (_, card, _, samples) in selected.items():
            by_env[card["env"]].append((problem_id, samples))
        envs = {env: _env_report(problems, per_problem, by_env_counts[env],
                                 seed=bootstrap_seed)
                for env, problems in sorted(by_env.items())}
        brackets = {set_id: bracket for set_id, (card, _) in sets.items()
                    if (bracket := _excluded_bracket(card, problems_per_set[set_id],
                                                     envs[card["env"]])) is not None}
        report = {
            "schema": REPORT_SCHEMA, "eval_id": eval_id, "created_at": clock(),
            **({"full_benchmark": brackets} if brackets else {}),
            "complete": all(r["complete"] for r in envs.values())
            and not counts["malformed_rows"],
            "envs": envs, "macro": _macro(envs),
            "protocol": provenance.get("protocol"),
            "protocol_json": provenance.get("protocol_json"),
            "protocol_sha256": provenance.get("protocol_sha256"),
            "protocol_bindings": bindings,
            "counts": {"unexpected_rows": counts["unexpected_rows"],
                       "malformed_rows": counts["malformed_rows"]},
            "headline": "missing and ungraded samples count as failures; "
                        "excluding_ungraded_and_missing leaves them out",
            "bootstrap": {"seed": bootstrap_seed, "level": 0.95, "unit": "problem"},
            "provenance": {
                **dict(provenance),
                "sets": [{"set_id": set_id, "env": card["env"], "source": card["source"],
                          "split": card.get("split"), "problems": problems_per_set[set_id],
                          "samples": samples_per_set[set_id],
                          "prompts_sha256": card["prompts_sha256"],
                          "grading_sha256": card["grading_sha256"],
                          "protocol_sha256": card.get("protocol_sha256"),
                          **({"training_overlap": card["protocol"]["disjointness"]}
                             if card.get("protocol") else {}),
                          "environment_manifest_sha256":
                              card.get("environment_manifest_sha256"),
                          "rl_disjointness": card.get("disjointness", {}).get("rl"),
                          "contamination_note":
                              card.get("disjointness", {}).get("contamination_note"),
                          # Sets built by `build_source_set` say what they are,
                          # and which training their rows overlap.
                          **({"source_kind": card["source_kind"],
                              "selection": card.get("selection"),
                              "training_overlap": card.get("disjointness")}
                             if "source_kind" in card else {}),
                          **(_taskset_grading(card, graders)
                             if card.get("source_kind") == "verifiers" else {})}
                         for set_id, (card, _) in sets.items()],
                "completion_keys": keys,
                "reliquary_version": _reliquary_version(),
            },
        }
        if job_rows is not None and all(
                type(row["tokens"]) is int and row["tokens"] >= 0
                for rows in per_problem.values() for row in rows):
            report["billing"] = {
                "basis": "completion_tokens_of_delivered_rows",
                "completion_tokens": sum(row["tokens"] for rows in per_problem.values() for row in rows),
            }
        report_path = directory / "report.json"
        report_path.write_text(json.dumps(report, sort_keys=True, indent=1))
        files = []
        output_paths = [graded_path, report_path]
        if service_contract is not None:
            from reliquary.services.mapping import export_grading_mapping
            output_paths += export_grading_mapping(directory, service_contract, sets, report,
                                                   generation_verified=job_rows is not None and job_rows.generation_verified,
                                                   generation_audit=("sampled" if job_rows is not None and job_rows.generation_status == "sampled" else "full"))
        for path in output_paths:
            key = f"{prefix}/{path.name}"
            # Hashed before the upload, from the bytes uploaded.
            digest = await asyncio.to_thread(_sha256, path)
            await platform.put_file(key, path)
            files.append({"name": path.name, "key": key, "bytes": path.stat().st_size,
                          "sha256": digest})
    finally:
        graders.close()
        shutil.rmtree(directory, ignore_errors=True)
    manifest = {
        "schema": REPORT_SCHEMA, "eval_id": eval_id, "created_at": report["created_at"],
        "request_sha256": request_digest(
            set_ids, keys, problems_per_set, samples_per_set,
            job_id=None if job_rows is None else job_rows.job.job_id,
            service_contract_sha256=None if service_contract is None else service_contract.sha256),
        "complete": report["complete"],
        "protocol_sha256": report["protocol_sha256"],
        "protocol_bindings": bindings,
        "rows": sum(len(v) for v in per_problem.values()), "files": files,
        "keys": [f["key"] for f in files] + [manifest_key],
        **({"service_contract_sha256": service_contract.sha256} if service_contract is not None else {}),
    }
    await platform.put_json(manifest_key, manifest)
    logger.info("eval %s graded: %d rows over %d sets", eval_id, manifest["rows"], len(sets))
    return manifest


async def _grade_batch(batch, graders: _Graders, per_problem, writer, pa, *,
                       verify_signed=None, provenance=None, eval_id=None, pregraded: bool = False) -> None:
    """Only EpisodeJobRows enables pregraded documents; uploads never do."""
    import base64
    import math

    signed = {}
    for row, (_, card, grading, _) in batch:
        if pregraded or card.get("interaction") != "signed_episode":
            continue
        key = (card["set_id"], row["problem_id"], row["sample_index"])
        try:
            if verify_signed is None:
                raise ValueError("signed receipt verification is unavailable")
            episode = row["episode"]
            binding = episode["binding"]
            expected = {"eval_id": eval_id, "task_id": provenance["task_id"],
                "model": {"repo": provenance["model"], "revision": provenance["revision"]},
                "set_id": card["set_id"], "problem_id": row["problem_id"],
                "sample_index": row["sample_index"], "protocol_sha256": provenance["protocol_sha256"],
                "worker_id": provenance["worker_id"], "lease_fence": provenance["lease_fence"]}
            if any(binding.get(name) != value for name, value in expected.items()):
                raise ValueError("signed result differs from the accepted worker lease")
            encoded = episode["state_base64"]
            if not isinstance(encoded, str) or len(encoded) > 128 * 1024**2:
                raise ValueError("signed final state exceeds its bounded envelope")
            state = base64.b64decode(encoded, validate=True)
            score = await verify_signed(binding, episode["transcript"], card=card, row=grading,
                                        final_state=state)
            if type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("signed reward is invalid")
            signed[key] = (float(score), "", False)
        except Exception as exc:
            signed[key] = (None, "signed_receipt_error: " + type(exc).__name__, False)

    def run() -> list[dict]:
        out = []
        for row, (set_id, card, grading, _) in batch:
            completion = row.get("completion")
            completion = completion if isinstance(completion, str) else ""
            episode_metrics = None
            tokens = int(row.get("completion_tokens") or 0)
            limit_cut = box_correct = None
            if pregraded:
                score, verdict = row["pregraded"]
                correct = None if score is None else verdict.get("graded_success") is True
                if verdict.get("limit_cut"):
                    limit_cut, box_correct = verdict["limit_cut"], verdict.get("box_success") is True
                detail = json.dumps(verdict, sort_keys=True)
                failed_format = False
            elif card.get("interaction") == "signed_episode":
                score, detail, failed_format = signed[(card["set_id"], row["problem_id"], row["sample_index"])]
            elif card.get("interaction") == "episode":
                try:
                    from reliquary.eval.agentic import load_telecom_benchmark, grade_telecom_episode
                    source = load_telecom_benchmark(card["environment_manifest_sha256"])
                    task = source.environment.get_task(grading["source_index"])
                    if digest(__import__("dataclasses").asdict(task)) != grading["reference_sha256"]:
                        raise ValueError("frozen episode task changed")
                    bounds = provenance["protocol"]
                    from reliquary.eval.runner import normalized_sampling, problem_seed
                    seed = (problem_seed(normalized_sampling(provenance["sampling"])["seed"],
                                         row["problem_id"]) + row["sample_index"]) % 2**31
                    if row["episode"]["seed"] != seed:
                        raise ValueError("episode seed differs from the frozen sampling")
                    reward = grade_telecom_episode(source, task=task, seed=seed,
                        episode_wire=row["episode"]["trace"], max_turns=bounds["max_turns"],
                        max_new_tokens=bounds["max_new_tokens"], max_episode_tokens=bounds["max_episode_tokens"],
                        episode_timeout_seconds=bounds["episode_timeout_seconds"])
                    trace = row["episode"]["trace"]
                    # Accounting comes from the replayed trajectory, not pod summaries.
                    episode_metrics = {"turns": len(trace["actions"]),
                        "tool_calls": sum("tool" in action for action in trace["actions"]),
                        "transcript_tokens": len(trace["tokens"]),
                        "stop_reason": trace["termination_reason"]}
                    tokens = sum(end - start for start, end in trace["assistant_spans"])
                    score, detail, failed_format = float(reward.reward), "", False
                except Exception as exc:
                    score, detail, failed_format = None, "episode_replay_error: " + type(exc).__name__, False
            else:
                score, detail, failed_format = graders.grade(grading, completion, card)
            if not pregraded and card.get("interaction") == "episode":
                accounting = episode_metrics or {}
                if episode_metrics is None:
                    tokens = None
            else:
                accounting = {} if pregraded else row.get("episode") or {}
            if not pregraded:
                correct = None if score is None else score >= 1.0
            out.append({
                "env": card["env"], "set_id": set_id, "problem_id": grading["problem_id"],
                "sample_index": int(row["sample_index"]), "completion": completion,
                "tokens": tokens,
                "finish_reason": str(row.get("finish_reason") or ""),
                "correct": correct, "score": score,
                "grader_detail": detail, "format_failure": failed_format,
                "episode_stop_reason": (accounting.get("stop_reason")
                                        if isinstance(accounting.get("stop_reason"), str)
                                        else None),
                "limit_cut": limit_cut, "box_correct": box_correct,
                **{key: (accounting.get(key) if type(accounting.get(key)) is int
                         and accounting[key] >= 0 else None)
                   for key in ("turns", "tool_calls", "transcript_tokens")},
            })
        return out

    # Graders are synchronous and may be slow: off the event loop.
    rows = await asyncio.to_thread(run)
    for row in rows:
        per_problem[row["problem_id"]].append(
            {k: row[k] for k in ("score", "correct", "finish_reason", "tokens",
                                 "format_failure", "turns", "tool_calls", "episode_stop_reason",
                                 "limit_cut", "box_correct")})
    table = pa.Table.from_pylist([{k: r[k] for k in GRADED_COLUMNS} for r in rows],
                                 schema=_graded_schema())
    await asyncio.to_thread(writer.write_table, table)


__all__ = [
    "EVALUATION_PREFIX",
    "GRADED_COLUMNS",
    "EPISODE_SCHEMES",
    "EpisodeJobRows",
    "JobRows",
    "collect_job_records",
    "episode_score",
    "exhausted_prompts",
    "job_complete",
    "GradeRequestError",
    "REPORT_SCHEMA",
    "SandboxUnavailable",
    "SetUnknown",
    "answer_text",
    "evaluation_prefix",
    "format_failed",
    "grade_evaluation",
    "load_sets",
    "request_digest",
    "require_gradable",
    "require_sandboxes",
    "validated_completion_keys",
]
