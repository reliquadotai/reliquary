"""The heartbeat says when the announcement watch has stopped watching: not running, or not observing completely."""

from __future__ import annotations

import importlib.util
import io
import json
import os
import re
import subprocess
import sys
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
STEP_NAMES = ("Run actions/checkout", "Install the watch's dependencies", "Read the chain and the receipts", "Report")
COLLECTOR, PAYER = "5" + "C" * 47, "5" + "P" * 47
WATCHED = f"Observed: collector {COLLECTOR} payer {PAYER} block 9650000"


def run(created, status="completed", conclusion="success", stage="observed", after=timedelta(minutes=2),
        branch="main", ended=None, observed_name=WATCHED, event="schedule"):
    """A run as ``gh run list`` gives it, with the steps ``gh run view --json jobs`` would give. Its last attempt's
    ``Observed`` step ends ``after`` the run's creation, or at ``ended`` (a re-run's attempt), and the run ends a
    minute later."""
    finished = ended or (datetime.fromisoformat(created.replace("Z", "+00:00")) + after).strftime(_ISO)
    *conclusions, marker = STAGES[stage]
    steps = [{"name": name, "conclusion": conclusion_,
              "completedAt": finished if conclusion_ == "success" else "0001-01-01T00:00:00Z"}
             for name, conclusion_ in zip(STEP_NAMES, conclusions)]
    # A skipped step keeps the name the workflow gives it when the report wrote none.
    steps.append({"name": observed_name if marker == "success" else hb.OBSERVED, "conclusion": marker,
                  "completedAt": finished if marker == "success" else "0001-01-01T00:00:00Z"})
    updated = (datetime.fromisoformat(finished.replace("Z", "+00:00")) + timedelta(minutes=1)).strftime(_ISO)
    return {"createdAt": created, "updatedAt": updated if status == "completed" else created, "status": status,
            "conclusion": conclusion, "databaseId": next(_ids), "headBranch": branch, "event": event, "attempt": 1,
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
    assert code == 0 and "last observed at 2026-12-06T09:02:00Z, block 9650000" in result["notes"][0]
    assert f"collector {COLLECTOR}, payer {PAYER}" in result["notes"][0]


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


def test_an_observation_counts_while_its_run_was_created_and_its_report_written_within_the_three_hours():
    # A run created at 08:50 that observed and reported at 09:05: both must be within three hours, so it counts until
    # 11:50, when its creation leaves the window, not until 12:05.
    late = run("2026-12-06T08:50:00Z", after=timedelta(minutes=15))
    assert beat([late], datetime(2026, 12, 6, 11, 49, tzinfo=timezone.utc))[0] == 0
    code, result = beat([late], datetime(2026, 12, 6, 11, 51, tzinfo=timezone.utc))
    assert code == 2 and "since 2026-12-06T09:05:00Z" in result["unread"][0]



@pytest.mark.parametrize("completed", ["", None, "not a time", "2026-12-06T11:05:00"])
def test_an_observed_step_without_a_readable_end_time_is_a_miss_in_a_run_created_within_the_window(completed):
    # No end time, one that cannot be read, or one without its zone: the observation does not count.
    def untimed(created, **kw):
        r = run(created, **kw)
        r["_jobs"][0]["steps"][-1]["completedAt"] = completed
        return r
    code, result = beat([untimed("2026-12-06T11:00:00Z")])
    assert code == 2 and "in any finished run on record" in result["unread"][0]
    # Created within the window, it is a miss: above an observation that counts, it is said as one.
    code, result = beat([untimed("2026-12-06T11:00:00Z"), run("2026-12-06T10:00:00Z")])
    assert code == 0 and "last observed at 2026-12-06T10:02:00Z" in result["notes"][0]
    assert "1 finished run(s) since did not" in result["notes"][0]
    # Three recent runs whose Observed step has no readable end time: the watch is reported, as for three that failed.
    recent = [untimed(f"2026-12-06T11:{m}:00Z") for m in (20, 30, 40)]
    code, result = beat([*recent, run("2026-12-06T10:00:00Z")])
    assert code == 2 and "since 2026-12-06T10:02:00Z" in result["unread"][0]
    # Created before the window (old runs re-run), they stay neutral: the observation below them still counts.
    old = [untimed(f"2026-12-0{d}T03:00:00Z", ended=f"2026-12-06T11:{m}:00Z") for d, m in ((2, 30), (3, 40), (4, 50))]
    code, result = beat([*old, run("2026-12-06T10:00:00Z")])
    assert code == 0 and "last observed at 2026-12-06T10:02:00Z" in result["notes"][0]
    assert "did not" not in result["notes"][0]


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
        assert hb.observation(run("2026-12-06T11:23:00Z", stage=stage)["_jobs"]) is None, stage
    assert hb.observation([]) is None and hb.observation([{"name": "watch"}]) is None
    assert hb.observation(run("2026-12-06T11:23:00Z")["_jobs"]) == {
        "at": "2026-12-06T11:25:00Z", "collector": COLLECTOR, "payer": PAYER, "block": 9650000}
    no_payer = run("2026-12-06T11:23:00Z", observed_name=f"Observed: collector {COLLECTOR} payer none block 7")
    assert hb.observation(no_payer["_jobs"])["payer"] is None
    # A step that succeeded under the bare name, with nothing said of what was watched, is not an observation.
    assert hb.observation(run("2026-12-06T11:23:00Z", observed_name=hb.OBSERVED)["_jobs"]) is None


def test_a_run_started_by_hand_off_main_never_counts():
    # Another branch's watch is another code: its observation renews nothing, and its failures are no miss either.
    off_main = run("2026-12-06T11:30:00Z", branch="feat/try-the-watch")
    code, result = beat([off_main, run("2026-12-06T08:00:00Z")])
    assert code == 2 and "since 2026-12-06T08:02:00Z" in result["unread"][0] and "watch on main" in result["unread"][0]
    failing = [run(f"2026-12-06T11:{m}:00Z", conclusion="failure", stage="install", branch="feat/try-the-watch")
               for m in (30, 40, 50)]
    assert beat([*failing, run("2026-12-06T11:00:00Z")])[0] == 0


def test_a_pull_requests_run_never_counts_even_from_a_branch_called_main():
    # A fork's pull request runs its own copy of the workflow, with any step name; its branch may be called main.
    forged = run("2026-12-06T11:30:00Z", event="pull_request")
    code, result = beat([forged, run("2026-12-06T08:00:00Z")])
    assert code == 2 and "since 2026-12-06T08:02:00Z" in result["unread"][0]
    for event in ("pull_request_target", "push", "workflow_run", None):
        assert beat([run("2026-12-06T11:30:00Z", event=event)])[0] == 2, event
    # Nor are its failures misses; the schedule's and a manual run's observations both count.
    failing = [run(f"2026-12-06T11:{m}:00Z", conclusion="failure", stage="install", event="pull_request")
               for m in (30, 40, 50)]
    assert beat([*failing, run("2026-12-06T11:00:00Z")])[0] == 0
    assert beat([run("2026-12-06T11:00:00Z", event="workflow_dispatch")])[0] == 0


def test_a_re_run_of_an_old_run_is_placed_when_it_ended_and_renews_nothing():
    # Re-run today, created two days ago: it ran the old run's commit. Its observation, today, renews nothing; the
    # last observation of a run created within the window is five hours old.
    rerun = run("2026-12-04T11:23:00Z", ended="2026-12-06T11:39:00Z")
    code, result = beat([rerun, run("2026-12-06T07:00:00Z")])
    assert code == 2 and "since 2026-12-06T11:39:00Z" in result["unread"][0]
    assert "run was created at 2026-12-04T11:23:00Z, outside the window" in result["unread"][0]
    # Nor is it a miss: a run created within the window, before it ended, still counts.
    code, result = beat([rerun, run("2026-12-06T11:00:00Z")])
    assert code == 0 and "last observed at 2026-12-06T11:02:00Z" in result["notes"][0]
    assert "did not" not in result["notes"][0]
    # A re-run of a run created within the window counts, dated by its Observed step.
    recent = run("2026-12-06T10:00:00Z", ended="2026-12-06T11:39:00Z")
    code, result = beat([recent, run("2026-12-06T07:00:00Z")])
    assert code == 0 and "last observed at 2026-12-06T11:39:00Z" in result["notes"][0]
    # Three old runs re-run after the last observation, all failing: they ran old code, so they are no misses either,
    # and the observation below them still counts.
    reruns = [run(f"2026-12-0{d}T03:00:00Z", conclusion="failure", stage="install", ended=f"2026-12-06T11:{m}:00Z")
              for d, m in ((2, 30), (3, 40), (4, 50))]
    code, result = beat([*reruns, run("2026-12-06T11:00:00Z")])
    assert code == 0 and "last observed at 2026-12-06T11:02:00Z" in result["notes"][0]
    assert "did not" not in result["notes"][0]
    # Runs created within the window that end after it without observing still count, three of them as an alert.
    failing = [run(f"2026-12-06T11:{m}:00Z", conclusion="failure", stage="install") for m in (20, 30, 40)]
    code, result = beat([*failing, run("2026-12-06T11:00:00Z")])
    assert code == 2 and "since 2026-12-06T11:02:00Z" in result["unread"][0]


def test_an_observed_step_dated_outside_the_window_does_not_count_whatever_its_runs_creation():
    # Both inside the window, as the payout pass's guard requires: the run's creation and its Observed step's end.
    odd = run("2026-12-06T11:00:00Z", ended="2026-12-05T11:00:00Z")
    assert beat([odd])[0] == 2
    # An observation merely old says when it was, and nothing of a re-run: its run was created before it, as always.
    code, result = beat([run("2026-12-06T07:00:00Z")])
    assert code == 2 and "since 2026-12-06T07:02:00Z: nothing" in result["unread"][0]
    assert "outside the window" not in result["unread"][0]


def test_past_the_window_it_stops_reading_once_it_has_an_observation_to_name():
    # A re-run of an old run on top, then runs that all ended more than three hours ago: none of them was created
    # within the window, so only the re-run's steps are read.
    rerun = run("2026-12-04T11:23:00Z", ended="2026-12-06T11:39:00Z")
    runs = [rerun, *hourly(10, stage="observed", newest="2026-12-06T07:00:00Z", conclusion="success")]
    read = []

    def reading(run_id):
        read.append(run_id)
        return jobs_of(runs)(run_id)

    code, result = hb.heartbeat(runs, NOW, reading)
    assert code == 2 and read == [rerun["databaseId"]]
    assert "since 2026-12-06T11:39:00Z (that observation's run was created at" in result["unread"][0]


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
    lists = json.dumps(runs) + "\n[]\n"
    code = hb.main(["2026-12-06T12:00:00Z"], stdin=io.StringIO(lists), stdout=out, jobs_of=jobs_of(runs))
    result = json.loads(out.getvalue())
    assert code == 2 and result["unread"]
    report = _load("payout_watch_report")
    ((kind, title, text),) = report.plan(result, code, "https://github.example/run/2", None)
    assert kind == "create" and title == "Payout watch: CANNOT READ" and "nothing is watching" in text
    # Nothing readable from gh, one of its lists unreadable or missing, or one too many: said as such, never taken as
    # no run, even beside a fresh observation.
    observed = run("2026-12-06T11:23:00Z")
    fresh = json.dumps([observed])
    assert hb.main(["2026-12-06T12:00:00Z"], stdin=io.StringIO(fresh + "\n[]"), stdout=io.StringIO(),
                   jobs_of=jobs_of([observed])) == 0
    for text in ("not json", "", json.dumps(runs) + '\n"gh run list failed"\n', '[] {"runs": []}', fresh,
                 fresh + "\n[]\n[]"):
        out = io.StringIO()
        assert hb.main(["2026-12-06T12:00:00Z"], stdin=io.StringIO(text), stdout=out,
                       jobs_of=jobs_of([observed])) == 2, text
        assert "could not read the watch's runs" in json.loads(out.getvalue())["unread"][0], text


def test_the_command_reads_one_list_per_event_one_after_the_other():
    scheduled, by_hand = run("2026-12-06T11:23:00Z"), run("2026-12-06T10:00:00Z", event="workflow_dispatch")
    text = json.dumps([scheduled]) + "\n" + json.dumps([by_hand, scheduled]) + "\n"
    seen = []

    def reading(run_id):
        seen.append(run_id)
        return jobs_of([scheduled, by_hand])(run_id)

    out = io.StringIO()
    assert hb.main(["2026-12-06T12:00:00Z"], stdin=io.StringIO(text), stdout=out, jobs_of=reading) == 0
    assert seen == [scheduled["databaseId"]]
    assert hb._lists(text) == [scheduled, by_hand], "each run once"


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
    # Named by the report, with the bare name when it wrote none.
    marker = names.index("${{ steps.report.outputs.observed_name || 'Observed' }}")
    assert marker > report
    condition = steps[marker]["if"]
    assert "always()" in condition and "steps.report.outcome == 'success'" in condition
    assert "steps.report.outputs.observed == 'true'" in condition
    (fail,) = [s for s in steps[marker + 1:] if "steps.watch.outputs.code != '0'" in s.get("if", "")]
    assert "always()" in fail["if"]


def test_the_heartbeat_reads_the_name_the_report_gives_the_observed_step(tmp_path, monkeypatch):
    report = _load("payout_watch_report")
    monkeypatch.setattr(report, "_gh", lambda *args: "[]" if args[:2] == ("issue", "list") else "")
    path, outputs = tmp_path / "watch.json", tmp_path / "outputs"
    path.write_text(json.dumps({"head": 9650000, "collector_coldkey": COLLECTOR, "payer": PAYER}))
    monkeypatch.setenv("GITHUB_OUTPUT", str(outputs))
    assert report.main([str(path), "0", "https://github.example/run/3"]) == 0
    written = dict(line.split("=", 1) for line in outputs.read_text().splitlines())
    assert written["observed"] == "true"
    step = {"name": written["observed_name"], "conclusion": "success", "completedAt": "2026-12-06T11:25:00Z"}
    assert hb.observation([{"steps": [step]}]) == {"at": "2026-12-06T11:25:00Z", "collector": COLLECTOR,
                                                   "payer": PAYER, "block": 9650000}


def test_the_heartbeat_reads_only_mains_runs_by_when_they_ended():
    (step,) = [s for s in _steps("payout-watch-heartbeat.yml") if s.get("id") == "heartbeat"]
    text = _run_block("payout-watch-heartbeat.yml", "heartbeat")
    assert "--branch main" in text and "updatedAt" in text and "headBranch" in text and step
    assert "headBranch,event," in text, "the event is read, so that a pull request's run is left out"
    assert "for event in schedule workflow_dispatch; do" in text and '--event "$event" --limit 20' in text


def _run_block(workflow, step_id):
    """The commands of a step's ``run: |`` block, as written."""
    lines = (ROOT / ".github" / "workflows" / workflow).read_text().splitlines()
    at = next(i for i, line in enumerate(lines) if line.strip() == f"id: {step_id}")
    at = next(i for i in range(at, len(lines)) if lines[i].strip() == "run: |")
    indent = len(lines[at + 1]) - len(lines[at + 1].lstrip())
    block = []
    for line in lines[at + 1:]:
        if line.strip() and len(line) - len(line.lstrip()) < indent:
            break
        block.append(line[indent:])
    return "\n".join(block) + "\n"


# Answers like GitHub's CLI: newest created first, filtered by branch and event, then the limit (20 by default).
FAKE_GH = """
import json, os, sys
args = sys.argv[1:]
runs = json.load(open(os.environ["FAKE_RUNS"]))
def opt(name, default=None):
    return args[args.index(name) + 1] if name in args else default
if args[:2] == ["run", "list"]:
    event = opt("--event")
    if event is not None and event == os.environ.get("FAKE_FAIL_EVENT"):
        sys.exit("HTTP 502")
    if event is not None and event == os.environ.get("FAKE_SILENT_EVENT"):
        sys.exit(0)
    picked = sorted((r for r in runs if r["headBranch"] == opt("--branch") and event in (None, r["event"])),
                    key=lambda r: r["createdAt"], reverse=True)[:int(opt("--limit", "20"))]
    print(json.dumps([{f: r[f] for f in opt("--json").split(",")} for r in picked], indent=2))
elif args[:2] == ["run", "view"]:
    (found,) = [r for r in runs if str(r["databaseId"]) == args[2]]
    print(json.dumps({"jobs": found["_jobs"]}))
else:
    sys.exit(f"unexpected gh {args}")
"""


def _heartbeat_step(tmp_path, runs, fail_event="", silent_event=""):
    """Runs the heartbeat step's own commands, in GitHub's default shell, against a fake ``gh``."""
    tools = tmp_path / "bin"
    tools.mkdir()
    (tmp_path / "fake_gh.py").write_text(FAKE_GH)
    fake_gh = f'"{sys.executable}" "{tmp_path / "fake_gh.py"}"'
    for name, command in (("gh", fake_gh), ("python3", f'"{sys.executable}"')):
        (tools / name).write_text(f'#!/bin/sh\nexec {command} "$@"\n')
        (tools / name).chmod(0o755)
    (tmp_path / "scripts").symlink_to(ROOT / "scripts")
    (tmp_path / "runs.json").write_text(json.dumps(runs))
    (tmp_path / "step.sh").write_text(_run_block("payout-watch-heartbeat.yml", "heartbeat"))
    env = {**os.environ, "PATH": f"{tools}{os.pathsep}{os.environ['PATH']}", "FAKE_RUNS": str(tmp_path / "runs.json"),
           "FAKE_FAIL_EVENT": fail_event, "FAKE_SILENT_EVENT": silent_event,
           "GITHUB_OUTPUT": str(tmp_path / "outputs")}
    subprocess.run(["bash", "--noprofile", "--norc", "-eo", "pipefail", "step.sh"], cwd=tmp_path, env=env, check=True,
                   capture_output=True, text=True, timeout=60)
    outputs = dict(line.split("=", 1) for line in (tmp_path / "outputs").read_text().splitlines())
    one_list = subprocess.run(["gh", "run", "list", "--workflow", "payout-watch.yml", "--branch", "main", "--limit",
                               "20", "--json", "databaseId"], env=env, check=True, capture_output=True, text=True)
    return outputs["code"], json.loads((tmp_path / "watch.json").read_text()), json.loads(one_list.stdout)


def _ago(minutes):
    return (datetime.now(timezone.utc) - timedelta(minutes=minutes)).strftime(_ISO)


def test_twenty_recent_pull_request_runs_never_push_a_scheduled_observation_out(tmp_path):
    # A fork's pull request, from a branch called main, run twenty times since the last scheduled observation.
    observed = run(_ago(60))
    forged = [run(_ago(minutes), event="pull_request", conclusion="failure", stage="install")
              for minutes in range(1, 21)]
    code, result, one_list = _heartbeat_step(tmp_path, [*forged, observed])
    assert observed["databaseId"] not in {r["databaseId"] for r in one_list}, "one list of twenty would miss it"
    assert code == "0" and "last observed at" in result["notes"][0]


def test_a_manual_observation_counts_from_its_own_list(tmp_path):
    by_hand = run(_ago(30), event="workflow_dispatch")
    forged = [run(_ago(minutes), event="pull_request", conclusion="failure", stage="install")
              for minutes in range(1, 21)]
    stale = [run(_ago(600 + 60 * hour)) for hour in range(20)]
    code, result, _ = _heartbeat_step(tmp_path, [*forged, by_hand, *stale])
    assert code == "0" and "last observed at" in result["notes"][0]


def test_a_list_that_fails_is_said_even_beside_a_good_one(tmp_path):
    code, result, _ = _heartbeat_step(tmp_path, [run(_ago(60))], fail_event="workflow_dispatch")
    assert code == "2" and "could not read the watch's runs" in result["unread"][0]


def test_a_list_that_is_missing_is_said_even_beside_a_fresh_observation(tmp_path):
    # gh succeeds but writes nothing for the manual runs: one list, holding a fresh scheduled observation.
    code, result, _ = _heartbeat_step(tmp_path, [run(_ago(30))], silent_event="workflow_dispatch")
    assert code == "2" and "could not read the watch's runs" in result["unread"][0]


def test_the_heartbeat_fails_its_own_run_while_the_watch_is_not_watching():
    steps = _steps("payout-watch-heartbeat.yml")
    failing = [s for s in steps if "steps.heartbeat.outputs.code != '0'" in s.get("if", "")]
    assert [s["name"] for s in failing] == ["Report", "Fail while the watch is not watching"]
