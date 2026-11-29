"""The base task's dataset snapshot: every record graded, then a filtered view (tiny fake stock and records)."""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from reliquary.base_task.export import export_snapshot
from reliquary.base_task.sources import StockSource
from reliquary.base_task.stock import build_stock

EOS = 99
WEIGHTS = {"math": 0.4, "science": 0.2, "code": 0.2, "chat": 0.2}


def _source(name: str, domain: str, reference) -> StockSource:
    return StockSource(name=name, hf_repo=f"fake/{name}", split="train", domain=domain,
                       licence="apache-2.0", verifiable=reference is not None, weight=1.0,
                       row_to_prompt=lambda row: (row["text"], reference))


def _stock(tmp_path: Path) -> Path:
    evals = tmp_path / "evals" / "e"
    evals.mkdir(parents=True)
    (evals / "prompts.jsonl").write_text(json.dumps(
        {"messages": [{"role": "user", "content": "an unrelated eval prompt"}]}) + "\n")
    sources = (_source("fake-math", "math", {"answer": "4"}),
               _source("fake-science", "science",
                       {"answer": "B", "kind": "mcq", "origin": "dataset generator"}),
               _source("fake-code", "code", {"tests": {"inputs": ["1\n"], "outputs": ["2\n"]}}),
               _source("fake-chat", "chat", None))
    texts = {"fake-math": "What is two plus two, in words of a sum?",
             "fake-science": "Which option names the noble gas? A) oxygen B) neon",
             "fake-code": "Read n and print n plus one on its own line.",
             "fake-chat": "Write a short poem about the harbour at dawn."}
    out = tmp_path / "stock"
    build_stock(out, total=5, seed=3, eval_sets=tmp_path / "evals", sources=sources,
                open_rows=lambda s: iter([{"text": texts[s.name]}]), domain_weights=WEIGHTS)
    return out


def _shards(stock: Path) -> dict[str, dict]:
    """Each source's shard card and its prompt index in that shard."""
    manifest = json.loads((stock / "manifest.json").read_text())
    found = {}
    for card in manifest["shards"]:
        lines = (stock / card["set_id"] / "grading.jsonl").read_text().splitlines()
        for index, line in enumerate(lines):
            found[json.loads(line)["source"]] = {"card": card, "index": index}
    return found


def _job(job_id: str, card: dict, *, thinking: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        job_id=job_id, prompt_source=card["prompt_source"], eos_token_id=EOS, seed=11,
        sampling=SimpleNamespace(draw="gumbel_max", n=1),
        renderer_id="chat-template-thinking-v1" if thinking else "chat-template-v1")


class _Records:
    """One submission per (prompt, slot); each holds one completion."""

    def __init__(self, completions: dict[str, list[tuple[int, int, str, bool]]]):
        # job_id -> [(prompt_index, slot, text, finished)]
        self.subs: dict[str, dict[str, dict]] = {}
        for job_id, rows in completions.items():
            self.subs[job_id] = {}
            for k, (prompt_index, slot, text, finished) in enumerate(rows):
                self.subs[job_id][f"{k:064x}"] = {
                    "hotkey": "HK", "prompt_index": prompt_index, "cursor": slot,
                    "rendered_prompt": "rendered", "completions": [
                        {"text": text, "tokens": [1, 2, EOS] if finished else [1, 2]}]}

    async def list_verdict_ids(self, job_id):
        return sorted(self.subs[job_id])

    async def read_verdict(self, job_id, sid):
        return {"passed": True, "audited": True}

    async def read_submission(self, job_id, sid):
        return self.subs[job_id].get(sid)

    async def list_voided_ids(self, job_id):
        return []

    async def read_voided(self, job_id, sid):
        return None


def _export(tmp_path, stock, jobs, completions):
    records = _Records(completions)

    async def read_job(job_id):
        return jobs[job_id], None

    out = tmp_path / "snapshot"
    stats = asyncio.run(export_snapshot(list(jobs), out, stock=stock, records=records,
                                        read_job=read_job, clock=lambda: 1000.0))

    def read(name):
        return [json.loads(line) for line in (out / name).read_text().splitlines()]

    return stats, read("all.jsonl"), read("filtered.jsonl"), out


def _verifiable_job(tmp_path):
    stock = _stock(tmp_path)
    shards = _shards(stock)
    card = shards["fake-math"]["card"]
    assert {shards[s]["card"]["set_id"] for s in ("fake-math", "fake-science", "fake-code")} == {card["set_id"]}
    return stock, shards, _job("base-v", card)


def test_math_answer_marked(tmp_path):
    stock, shards, job = _verifiable_job(tmp_path)
    math, science = shards["fake-math"]["index"], shards["fake-science"]["index"]
    stats, rows, _, _ = _export(tmp_path, stock, {"base-v": job}, {"base-v": [
        (math, 0, "Two plus two is \\boxed{4}.", True),
        (math, 1, "I think it is \\boxed{5}.", True),
        (math, 2, "No box at all: 4", True),
        (science, 0, "Neon is noble. Answer: B", True),
        (science, 1, "\\boxed{A}", True),
    ]})
    by_text = {r["output"]: r for r in rows}
    assert by_text["Two plus two is \\boxed{4}."]["correct"] is True
    assert by_text["I think it is \\boxed{5}."]["correct"] is False
    assert by_text["No box at all: 4"]["correct"] is False
    assert by_text["No box at all: 4"]["grader_detail"] == "format_failure"
    assert by_text["Neon is noble. Answer: B"]["correct"] is True
    assert by_text["\\boxed{A}"]["correct"] is False
    first = by_text["Two plus two is \\boxed{4}."]
    assert first["domain"] == "math" and first["verifiable"] is True
    assert (first["job_id"], first["seed"], first["sample_index"]) == ("base-v", 11, 0)
    assert first["problem_id"] == f"{job.prompt_source.split(':')[1]}-{math:06d}"
    assert first["completion_tokens"] == 3 and first["truncated"] is False
    assert first["output_sha256"] == hashlib.sha256(first["output"].encode()).hexdigest()
    assert stats["records"] == 5 and stats["correct"] == 2 and stats["incorrect"] == 3


def test_math_answer_read_after_the_reasoning_block(tmp_path):
    stock, shards, _ = _verifiable_job(tmp_path)
    math = shards["fake-math"]["index"]
    job = _job("base-t", shards["fake-math"]["card"], thinking=True)
    _, rows, _, _ = _export(tmp_path, stock, {"base-t": job}, {"base-t": [
        (math, 0, "maybe \\boxed{4}</think>So \\boxed{5}.", True),
        (math, 1, "hmm \\boxed{5}</think>So \\boxed{4}.", True),
    ]})
    assert [r["correct"] for r in rows] == [False, True]


def test_code_left_ungraded(tmp_path):
    stock, shards, job = _verifiable_job(tmp_path)
    code = shards["fake-code"]["index"]
    stats, rows, filtered, _ = _export(tmp_path, stock, {"base-v": job}, {"base-v": [
        (code, 0, "```python\nprint(int(input()) + 1)\n```", True)]})
    assert rows[0]["domain"] == "code" and rows[0]["verifiable"] is True
    assert rows[0]["correct"] is None and rows[0]["grader_detail"] == "code_not_graded"
    assert filtered == []
    assert stats["ungraded"] == {"code_not_graded": 1}


def test_code_kept_aside_for_grading(tmp_path):
    stock, shards, job = _verifiable_job(tmp_path)
    code, math = shards["fake-code"]["index"], shards["fake-math"]["index"]
    stats, _, filtered, out = _export(tmp_path, stock, {"base-v": job}, {"base-v": [
        (code, 0, "program one", True), (code, 1, "program one", True),
        (code, 2, "program cut", False), (code, 3, "program two", True),
        (math, 0, "\\boxed{4}", True)]})
    aside = [json.loads(line) for line in (out / "ungraded.jsonl").read_text().splitlines()]
    assert [r["output"] for r in aside] == ["program one", "program two"]
    assert all(r["domain"] == "code" and r["correct"] is None for r in aside)
    assert [r["output"] for r in filtered] == ["\\boxed{4}"]
    assert stats["ungraded_kept"] == 2 and stats["ungraded_duplicates_dropped"] == 1


def test_truncated_flagged_and_filtered(tmp_path):
    stock, shards, job = _verifiable_job(tmp_path)
    chat_card = shards["fake-chat"]["card"]
    chat, math = shards["fake-chat"]["index"], shards["fake-math"]["index"]
    jobs = {"base-v": job, "base-o": _job("base-o", chat_card)}
    stats, rows, filtered, _ = _export(tmp_path, stock, jobs, {
        "base-v": [(math, 0, "cut but boxed \\boxed{4}", False),
                   (math, 1, "\\boxed{4}", True)],
        "base-o": [(chat, 0, "A poem, finished.", True),
                   (chat, 1, "A poem, cut at the bu", False)],
    })
    by_text = {r["output"]: r for r in rows}
    assert by_text["cut but boxed \\boxed{4}"]["truncated"] is True
    assert by_text["A poem, cut at the bu"]["truncated"] is True
    assert by_text["A poem, finished."]["verifiable"] is False
    assert by_text["A poem, finished."]["correct"] is None
    assert len(rows) == 4
    assert sorted(r["output"] for r in filtered) == ["A poem, finished.", "\\boxed{4}"]
    assert stats["truncated"] == 2 and stats["filtered"] == 2


def test_filtered_dedup(tmp_path):
    stock, shards, job = _verifiable_job(tmp_path)
    chat_card = shards["fake-chat"]["card"]
    chat, math = shards["fake-chat"]["index"], shards["fake-math"]["index"]
    jobs = {"base-v": job, "base-o": _job("base-o", chat_card)}
    stats, rows, filtered, out = _export(tmp_path, stock, jobs, {
        "base-v": [(math, 0, "\\boxed{4}", True), (math, 1, "\\boxed{4}", True)],
        "base-o": [(chat, 0, "Same words.", True), (chat, 1, "Same words.", True)],
    })
    assert len(rows) == 4
    assert [r["output"] for r in filtered] == ["\\boxed{4}", "Same words."]
    assert stats["duplicates_dropped"] == 2
    assert json.loads((out / "stats.json").read_text()) == stats


def test_refuses_a_stock_that_is_not_the_jobs(tmp_path):
    stock, shards, job = _verifiable_job(tmp_path)
    (stock / job.prompt_source.split(":")[1] / "grading.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="grading.jsonl"):
        _export(tmp_path, stock, {"base-v": job}, {"base-v": []})


def test_refuses_grading_rows_out_of_order(tmp_path):
    stock, shards, job = _verifiable_job(tmp_path)
    directory = stock / job.prompt_source.split(":")[1]
    lines = (directory / "grading.jsonl").read_text().splitlines(keepends=True)
    lines[0], lines[1] = lines[1], lines[0]
    body = "".join(lines)
    (directory / "grading.jsonl").write_text(body)
    card = json.loads((directory / "set.json").read_text())
    card["grading_sha256"] = hashlib.sha256(body.encode()).hexdigest()
    (directory / "set.json").write_text(json.dumps(card))
    with pytest.raises(ValueError, match="grading row 0"):
        _export(tmp_path, stock, {"base-v": job}, {"base-v": [(0, 0, "anything", True)]})


def test_refuses_a_non_empty_output(tmp_path):
    stock, shards, job = _verifiable_job(tmp_path)
    (tmp_path / "snapshot").mkdir()
    (tmp_path / "snapshot" / "old").write_text("x")
    with pytest.raises(FileExistsError):
        _export(tmp_path, stock, {"base-v": job}, {"base-v": []})


def test_cli_export_refuses_a_non_empty_output(tmp_path):
    from typer.testing import CliRunner

    from reliquary.cli.main import app

    (tmp_path / "snapshot").mkdir()
    (tmp_path / "snapshot" / "old").write_text("x")
    result = CliRunner().invoke(app, ["base-stock", "export", "base-v", "--stock", str(tmp_path),
                                      "--out", str(tmp_path / "snapshot")])
    assert result.exit_code == 1 and "not empty" in result.output
