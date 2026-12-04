"""The heartbeat says when the announcement watch has stopped watching: not running, or failing before it observes."""

from __future__ import annotations

import importlib.util
import io
import json
import re
from datetime import datetime, timedelta, timezone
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
_ids = iter(range(1, 10_000))


def run(created, status="completed", conclusion="success", observed=True):
    """A run as ``gh run list`` gives it, with the steps ``gh run view --json jobs`` would give."""
    steps = [{"name": "Read the chain and the receipts", "conclusion": "success"},
             {"name": "Report", "conclusion": "success"},
             {"name": hb.OBSERVED, "conclusion": "success" if observed else "skipped"}]
    return {"createdAt": created, "status": status, "conclusion": conclusion, "databaseId": next(_ids),
            "_jobs": [{"name": "watch", "steps": steps}]}


def jobs_of(runs):
    by_id = {r["databaseId"]: r["_jobs"] for r in runs}
    return lambda run_id: by_id[run_id]


def beat(runs, now=NOW):
    return hb.heartbeat(runs, now, jobs_of(runs))


def hourly(count, *, observed, newest="2026-12-06T11:23:00Z", conclusion="failure"):
    start = datetime.fromisoformat(newest.replace("Z", "+00:00"))
    return [run((start - timedelta(hours=i)).strftime("%Y-%m-%dT%H:%M:%SZ"), conclusion=conclusion,
                observed=observed) for i in range(count)]


@pytest.mark.parametrize("conclusion", ["success", "failure"])
def test_a_watch_that_observed_lately_is_alive_whatever_it_found(conclusion):
    # Red with an alert is a run that watched: its report is written.
    code, result = beat([run("2026-12-06T09:00:00Z", conclusion=conclusion)])
    assert code == 0 and "last observed in its run of 2026-12-06T09:00:00Z" in result["notes"][0]


def test_runs_that_fail_before_they_observe_do_not_keep_it_alive():
    # The case found in review: every run red before the chain is read or the report written (an install that
    # fails, a crash, the report itself), each finished, none observing. It used to count as alive.
    runs = hourly(50, observed=False)
    code, result = beat(runs)
    assert code == 2 and "in any finished run on record" in result["unread"][0]
    assert "nothing is watching" in result["unread"][0]


@pytest.mark.parametrize("misses, code", [(2, 0), (3, 2)])
def test_three_finished_runs_in_a_row_without_observing_are_reported_within_the_three_hours(misses, code):
    # Run by hand, three red runs can come within minutes of the last good one.
    runs = [run(f"2026-12-06T11:{50 + i}:00Z", conclusion="failure", observed=False) for i in range(misses)]
    runs.append(run("2026-12-06T11:23:00Z"))
    got, result = beat(runs)
    assert got == code
    if code:
        assert "since its run of 2026-12-06T11:23:00Z" in result["unread"][0]
    else:
        assert f"{misses} finished run(s) since did not" in result["notes"][0]


@pytest.mark.parametrize("runs, said", [
    ([run("2026-12-06T08:59:59Z")], "since its run of 2026-12-06T08:59:59Z"),
    ([], "in any finished run on record"),
    # Started and never finished, or a fork's skipped run: neither says anything, the last observation ages out.
    ([run("2026-12-06T11:23:00Z", status="in_progress", conclusion="", observed=False),
      run("2026-12-06T09:23:00Z", conclusion="skipped", observed=False),
      run("2026-12-05T23:23:00Z")], "since its run of 2026-12-05T23:23:00Z"),
])
def test_a_watch_that_has_not_observed_for_three_hours_is_reported(runs, said):
    code, result = beat(runs)
    assert code == 2 and said in result["unread"][0] and "nothing is watching" in result["unread"][0]


def test_cancelled_runs_are_runs_that_did_not_observe():
    runs = [run(f"2026-12-06T11:{m}:00Z", conclusion="cancelled", observed=False) for m in (30, 40, 50)]
    assert beat([*runs, run("2026-12-06T11:00:00Z")])[0] == 2
    assert beat([*runs[1:], run("2026-12-06T11:00:00Z")])[0] == 0


def test_only_the_observed_step_succeeding_counts():
    failed_report = run("2026-12-06T11:23:00Z", conclusion="failure", observed=False)
    failed_report["_jobs"][0]["steps"][1]["conclusion"] = "failure"
    assert hb.observed(failed_report["_jobs"]) is False
    assert hb.observed([]) is False and hb.observed([{"name": "watch"}]) is False
    assert hb.observed(run("2026-12-06T11:23:00Z")["_jobs"]) is True


def test_the_newest_observation_counts_whatever_the_order():
    runs = [run("2026-12-05T01:00:00Z"), run("2026-12-06T11:00:00Z"), run("2026-12-04T01:00:00Z")]
    assert beat(runs)[0] == 0


def test_it_reads_one_run_when_the_newest_observed():
    runs = hourly(20, observed=True, conclusion="success")
    seen = []

    def reading(run_id):
        seen.append(run_id)
        return jobs_of(runs)(run_id)

    assert hb.heartbeat(runs, NOW, reading)[0] == 0 and seen == [runs[0]["databaseId"]]


def test_runs_it_cannot_read_are_said():
    def failing(run_id):
        raise OSError("HTTP 502")

    code, result = hb.heartbeat([run("2026-12-06T11:23:00Z")], NOW, failing)
    assert code == 2 and "could not read the watch's runs: HTTP 502" in result["unread"][0]


def test_the_same_silence_is_said_once_not_every_hour():
    report = _load("payout_watch_report")
    runs = [*hourly(4, observed=False, newest="2026-12-06T11:23:00Z"), run("2026-12-06T07:23:00Z")]
    code, first = beat(runs)
    ((kind, _, text),) = report.plan(first, code, "https://github.example/run/1", None)
    issue = {"number": 9, "body": text, "comments": []}
    later = [*hourly(1, observed=False, newest="2026-12-06T12:23:00Z"), *runs]
    code, again = beat(later, NOW + timedelta(hours=1))
    assert code == 2 and report.plan(again, code, "https://github.example/run/2", issue) == []


def test_the_command_reads_the_runs_and_prints_a_result_the_report_takes():
    runs = [run("2026-12-06T02:00:00Z")]
    out = io.StringIO()
    code = hb.main(["2026-12-06T12:00:00Z"], stdin=io.StringIO(json.dumps(runs)), stdout=out, jobs_of=jobs_of(runs))
    result = json.loads(out.getvalue())
    assert code == 2 and result["unread"]
    report = _load("payout_watch_report")
    ((kind, title, text),) = report.plan(result, code, "https://github.example/run/2", None)
    assert kind == "create" and title == "Payout watch: CANNOT READ" and "nothing is watching" in text
    # Nothing readable from gh: no run on record, reported.
    assert hb.main(["2026-12-06T12:00:00Z"], stdin=io.StringIO("not json"), stdout=io.StringIO()) == 2


# --- the workflows give the heartbeat what it counts ---------------------------------------------------------------

def _steps(name):
    text = (ROOT / ".github" / "workflows" / name).read_text()
    # Each step of the one job: its name, id, condition and command line, as written.
    return [dict(re.findall(r"^ {8}(name|id|if|run): ?(.*)$", " " * 8 + block, re.MULTILINE))
            for block in re.split(r"^ {6}- ", text, flags=re.MULTILINE)[1:]]


def test_the_watch_marks_a_run_that_observed_after_its_report_and_fails_while_something_is_wrong():
    steps = _steps("payout-watch.yml")
    names = [s.get("name") for s in steps]
    report = names.index("Report")
    assert steps[report].get("id") == "report" and steps[report].get("if") == "always()"
    marker = names.index(hb.OBSERVED)
    assert marker > report
    condition = steps[marker]["if"]
    assert "always()" in condition and "steps.report.outcome == 'success'" in condition
    assert "steps.report.outputs.observed == 'true'" in condition
    (fail,) = [s for s in steps[marker + 1:] if "steps.watch.outputs.code != '0'" in s.get("if", "")]
    assert "always()" in fail["if"]


def test_the_heartbeat_fails_its_own_run_while_the_watch_is_not_watching():
    steps = _steps("payout-watch-heartbeat.yml")
    failing = [s for s in steps if "steps.heartbeat.outputs.code != '0'" in s.get("if", "")]
    assert [s["name"] for s in failing] == ["Report", "Fail while the watch is not watching"]
