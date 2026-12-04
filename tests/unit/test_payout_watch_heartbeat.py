"""The heartbeat says when the announcement watch has stopped running."""

from __future__ import annotations

import importlib.util
import io
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


hb = _load("payout_watch_heartbeat")
NOW = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)


def run(created, status="completed", conclusion="success"):
    return {"createdAt": created, "status": status, "conclusion": conclusion, "databaseId": 1}


@pytest.mark.parametrize("conclusion", ["success", "failure"])
def test_a_watch_that_ran_lately_is_alive_whatever_it_found(conclusion):
    code, result = hb.heartbeat([run("2026-12-06T09:00:00Z", conclusion=conclusion)], NOW)
    assert code == 0 and "last ran at 2026-12-06T09:00:00Z" in result["notes"][0]


@pytest.mark.parametrize("runs, said", [
    ([run("2026-12-06T08:59:59Z")], "last ran at 2026-12-06T08:59:59Z"),
    ([], "has no finished run on record"),
    # Started and never finished, cancelled, or skipped: none of them looked at the chain.
    ([run("2026-12-06T11:23:00Z", status="in_progress", conclusion=""),
      run("2026-12-06T10:23:00Z", conclusion="cancelled"),
      run("2026-12-06T09:23:00Z", conclusion="skipped"),
      run("2026-12-05T23:23:00Z")], "last ran at 2026-12-05T23:23:00Z"),
])
def test_a_watch_that_has_not_run_for_three_hours_is_reported(runs, said):
    code, result = hb.heartbeat(runs, NOW)
    assert code == 2 and said in result["unread"][0] and "nothing is watching" in result["unread"][0]


def test_the_newest_run_counts_whatever_the_order():
    runs = [run("2026-12-05T01:00:00Z"), run("2026-12-06T11:00:00Z"), run("2026-12-04T01:00:00Z")]
    assert hb.heartbeat(runs, NOW)[0] == 0


def test_the_command_reads_the_runs_and_prints_a_result_the_report_takes():
    out = io.StringIO()
    code = hb.main(["2026-12-06T12:00:00Z"], stdin=io.StringIO(json.dumps([run("2026-12-06T02:00:00Z")])),
                   stdout=out)
    result = json.loads(out.getvalue())
    assert code == 2 and result["unread"]
    report = _load("payout_watch_report")
    ((kind, title, text),) = report.plan(result, code, "https://github.example/run/2", None)
    assert kind == "create" and title == "Payout watch: CANNOT READ" and "nothing is watching" in text
    # Nothing readable from gh: no run on record, reported.
    assert hb.main(["2026-12-06T12:00:00Z"], stdin=io.StringIO("not json"), stdout=io.StringIO()) == 2
