"""The heartbeat says when the announcement watch has stopped watching: not running, or not observing completely."""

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
_ISO = "%Y-%m-%dT%H:%M:%SZ"

# The steps of payout-watch.yml, as each kind of run leaves them (gh run view --json jobs).
STAGES = {
    # A complete observation, its report written: whatever it found, green or red with an anomaly.
    "observed": ("success", "success", "success", "success", "success"),
    # The checkout failed: nothing ran, the report has no script.
    "checkout": ("failure", "skipped", "skipped", "failure", "skipped"),
    # The install failed: the report writes CANNOT READ, nothing observed.
    "install": ("success", "failure", "skipped", "success", "skipped"),
    # Read, but not all of it (head read, the announcements or the receipts not): CANNOT READ, written.
    "incomplete": ("success", "success", "success", "success", "skipped"),
    # Read completely, but the report could not write its issue (issues off, the API failing, no token scope).
    "reporter": ("success", "success", "success", "failure", "skipped"),
}
STEP_NAMES = ("Run actions/checkout", "Install the watch's dependencies", "Read the chain and the receipts", "Report",
              hb.OBSERVED)


def run(created, status="completed", conclusion="success", stage="observed", after=timedelta(minutes=2)):
    """A run as ``gh run list`` gives it, with the steps ``gh run view --json jobs`` would give. A run that observed
    finishes its ``Observed`` step ``after`` its start."""
    finished = (datetime.fromisoformat(created.replace("Z", "+00:00")) + after).strftime(_ISO)
    steps = [{"name": name, "conclusion": conclusion_,
              "completedAt": finished if conclusion_ == "success" else "0001-01-01T00:00:00Z"}
             for name, conclusion_ in zip(STEP_NAMES, STAGES[stage])]
    return {"createdAt": created, "status": status, "conclusion": conclusion, "databaseId": next(_ids),
            "_jobs": [{"name": "watch", "steps": steps}]}


def jobs_of(runs):
    by_id = {r["databaseId"]: r["_jobs"] for r in runs}
    return lambda run_id: by_id[run_id]


def beat(runs, now=NOW):
    return hb.heartbeat(runs, now, jobs_of(runs))


def hourly(count, *, stage, newest="2026-12-06T11:23:00Z", conclusion="failure"):
    start = datetime.fromisoformat(newest.replace("Z", "+00:00"))
    return [run((start - timedelta(hours=i)).strftime(_ISO), conclusion=conclusion, stage=stage) for i in range(count)]


@pytest.mark.parametrize("conclusion", ["success", "failure"])
def test_a_complete_observation_lately_keeps_it_alive_whatever_it_found(conclusion):
    # Red with an anomaly found is a run that watched: its observation is complete and its report written.
    code, result = beat([run("2026-12-06T09:00:00Z", conclusion=conclusion)])
    assert code == 0 and "last observed at 2026-12-06T09:02:00Z" in result["notes"][0]


@pytest.mark.parametrize("stage", ["checkout", "install"])
def test_a_series_of_failures_before_the_read_is_reported(stage):
    # The case found in review: every run red before the chain is read, each finished. It used to count as alive.
    code, result = beat(hourly(50, stage=stage))
    assert code == 2 and "in any finished run on record" in result["unread"][0]
    assert "nothing is watching" in result["unread"][0]


def test_a_series_of_reporter_failures_is_reported():
    # The chain read completely every hour, but the issue never written: no one would know what it found.
    runs = [*hourly(3, stage="reporter", newest="2026-12-06T11:23:00Z"), run("2026-12-06T08:23:00Z")]
    code, result = beat(runs, NOW - timedelta(minutes=30))
    assert code == 2 and "since 2026-12-06T08:25:00Z" in result["unread"][0]
    code, _ = beat(hourly(50, stage="reporter"))
    assert code == 2


def test_incomplete_reads_do_not_renew_it():
    # Head read, the payer's announcements or the receipts not: CANNOT READ in the issue, and no renewal here.
    code, result = beat([run("2026-12-06T11:50:00Z", stage="incomplete"),
                         run("2026-12-06T11:40:00Z", stage="incomplete"),
                         run("2026-12-06T11:30:00Z", stage="incomplete"), run("2026-12-06T11:00:00Z")])
    assert code == 2 and "since 2026-12-06T11:02:00Z" in result["unread"][0]
    assert beat(hourly(50, stage="incomplete"))[0] == 2


@pytest.mark.parametrize("misses, code", [(2, 0), (3, 2)])
def test_three_finished_runs_in_a_row_without_observing_are_reported_within_the_three_hours(misses, code):
    # Run by hand, three red runs can come within minutes of the last good one.
    runs = [run(f"2026-12-06T11:{50 + i}:00Z", conclusion="failure", stage="install") for i in range(misses)]
    runs.append(run("2026-12-06T11:23:00Z"))
    got, result = beat(runs)
    assert got == code
    if code:
        assert "since 2026-12-06T11:25:00Z" in result["unread"][0]
    else:
        assert f"{misses} finished run(s) since did not" in result["notes"][0]


def test_the_observation_is_timed_when_its_report_was_written_not_when_its_run_started():
    # A run started at 08:50 that observed and reported at 09:05: three hours from 09:05.
    late = run("2026-12-06T08:50:00Z", after=timedelta(minutes=15))
    assert beat([late], datetime(2026, 12, 6, 12, 4, tzinfo=timezone.utc))[0] == 0
    assert beat([late], datetime(2026, 12, 6, 12, 6, tzinfo=timezone.utc))[0] == 2


@pytest.mark.parametrize("runs, said", [
    ([run("2026-12-06T08:50:00Z")], "since 2026-12-06T08:52:00Z"),
    ([], "in any finished run on record"),
    # Started and never finished, or a fork's skipped run: neither says anything, the last observation ages out.
    ([run("2026-12-06T11:23:00Z", status="in_progress", conclusion="", stage="incomplete"),
      run("2026-12-06T09:23:00Z", conclusion="skipped", stage="checkout"),
      run("2026-12-05T23:23:00Z")], "since 2026-12-05T23:25:00Z"),
])
def test_a_watch_that_has_not_observed_for_three_hours_is_reported(runs, said):
    code, result = beat(runs)
    assert code == 2 and said in result["unread"][0] and "nothing is watching" in result["unread"][0]


def test_cancelled_runs_are_runs_that_did_not_observe():
    # A run that ran out of time is cancelled before its report: it does not observe.
    runs = [run(f"2026-12-06T11:{m}:00Z", conclusion="cancelled", stage="install") for m in (30, 40, 50)]
    assert beat([*runs, run("2026-12-06T11:00:00Z")])[0] == 2
    assert beat([*runs[1:], run("2026-12-06T11:00:00Z")])[0] == 0


def test_only_the_observed_step_succeeding_counts():
    for stage in ("checkout", "install", "incomplete", "reporter"):
        assert hb.observed(run("2026-12-06T11:23:00Z", stage=stage)["_jobs"]) is None, stage
    assert hb.observed([]) is None and hb.observed([{"name": "watch"}]) is None
    assert hb.observed(run("2026-12-06T11:23:00Z")["_jobs"]) == "2026-12-06T11:25:00Z"


def test_the_newest_observation_counts_whatever_the_order():
    runs = [run("2026-12-05T01:00:00Z"), run("2026-12-06T11:00:00Z"), run("2026-12-04T01:00:00Z")]
    assert beat(runs)[0] == 0


def test_it_reads_one_run_when_the_newest_observed():
    runs = hourly(20, stage="observed", conclusion="success")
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
    runs = [*hourly(4, stage="reporter", newest="2026-12-06T11:23:00Z"), run("2026-12-06T07:23:00Z")]
    code, first = beat(runs)
    ((kind, _, text),) = report.plan(first, code, "https://github.example/run/1", None)
    issue = {"number": 9, "body": text, "comments": []}
    later = [*hourly(1, stage="install", newest="2026-12-06T12:23:00Z"), *runs]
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
