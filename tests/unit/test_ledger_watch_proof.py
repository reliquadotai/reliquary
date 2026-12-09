"""A payout pass reads on GitHub whether the announcement watch is watching, before it announces."""

from __future__ import annotations

import asyncio
import concurrent.futures
import email.utils
import importlib.util
import inspect
import io
import itertools
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from reliquary.ledger import watch_proof as wp

ROOT = Path(__file__).resolve().parents[2]
NOW = 1_796_472_300.0


def _date(at=NOW):
    """An answer's ``Date`` header, as GitHub writes it."""
    return email.utils.formatdate(at, usegmt=True)
COLLECTOR, PAYER = "5Collector", "5Payer"
HOUR = 3600.0


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(run_id=1, *, ended=NOW - 600, **changes):
    """A finished run of the watch as GitHub's API lists it: main's own file, started by the schedule."""
    run = {"id": run_id, "status": "completed", "conclusion": "success", "head_branch": "main", "event": "schedule",
           "path": ".github/workflows/payout-watch.yml", "run_attempt": 1, "head_sha": "ab" * 20,
           "html_url": f"https://github.com/reliquadotai/reliquary/actions/runs/{run_id}",
           "created_at": wp._utc(ended - 120), "updated_at": wp._utc(ended),
           "repository": {"full_name": "reliquadotai/reliquary"},
           "head_repository": {"full_name": "reliquadotai/reliquary"}}
    run.update(changes)
    return run


def _name(collector=COLLECTOR, payer=PAYER, block=9_650_000):
    return f"Observed: collector {collector} payer {payer or 'none'} block {block}"


ALLOWED = "New announcements: allowed"


def _said(*verdicts):
    """The steps a job holds after ``Observed``: each a name (it succeeded) or a (name, conclusion)."""
    return [{"name": said, "conclusion": "success"} if isinstance(said, str)
            else {"name": said[0], "conclusion": said[1]} for said in verdicts]


def _jobs(at=NOW - 660, *, name=None, conclusion="success", verdicts=(ALLOWED,)):
    """A run's jobs as GitHub's API lists them: the watch's steps, the last ones named by the report: what it
    observed, then what it says of new announcements (``verdicts``; none: a watch older than that rule)."""
    return [{"name": "watch", "steps": [
        {"name": "Run actions/checkout", "conclusion": "success", "completed_at": wp._utc(NOW - 3 * HOUR)},
        {"name": _name() if name is None else name, "conclusion": conclusion,
         "completed_at": None if at is None else wp._utc(at)}, *_said(*verdicts)]}]


# -- which runs count ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("changes", [
    {},
    {"event": "workflow_dispatch"},
    {"conclusion": "failure"},          # red with an anomaly found: it still observed
    {"run_attempt": 3},
])
def test_a_finished_run_of_mains_own_watch_started_by_its_schedule_or_a_person_counts(changes):
    assert wp.counted(_run(**changes))


@pytest.mark.parametrize("changes", [
    {"event": "pull_request"},
    {"event": "pull_request_target"},
    {"event": "push"},
    {"event": None},
    {"head_branch": "feat/another-watch"},
    {"path": ".github/workflows/another.yml"},
    {"path": ".github/workflows/payout-watch.yml@refs/pull/1/merge"},
    {"status": "in_progress"},
    {"status": "queued"},
    {"head_repository": {"full_name": "someone/reliquary"}},     # a fork, whose branch may be called main
    {"head_repository": None},
    {"repository": {"full_name": "someone/reliquary"}},
    {"repository": None},
    {"id": "1"},
    {"id": True},
    {"id": None},
])
def test_any_other_run_does_not_count(changes):
    assert not wp.counted(_run(**changes))


# -- what a run observed ---------------------------------------------------------------------------------------------


def test_an_observation_is_the_succeeded_observed_step_with_its_time_and_what_it_names():
    run = _run(41, event="workflow_dispatch", run_attempt=2)
    assert wp.observation(run, _jobs()) == {
        "at": NOW - 660, "at_utc": wp._utc(NOW - 660), "collector": COLLECTOR, "payer": PAYER, "block": 9_650_000,
        "run_id": 41, "run_attempt": 2, "event": "workflow_dispatch", "run_created_at": run["created_at"],
        "head_sha": "ab" * 20, "run_url": "https://github.com/reliquadotai/reliquary/actions/runs/41",
        "new_announcements": "allowed", "blocked_by": [], "verdict_steps": [[ALLOWED, "success"]]}
    # The watch that knows no payer yet says so: no payer was watched.
    assert wp.observation(run, _jobs(name=_name(payer=None)))["payer"] is None


@pytest.mark.parametrize("jobs", [
    [],
    None,
    [{"name": "watch"}],
    _jobs(conclusion="failure"),
    _jobs(conclusion="skipped"),
    _jobs(conclusion=None),
    _jobs(at=None),                                              # a step with no time proves no age
    _jobs(name="Observed"),                                      # the report did not name what was watched
    _jobs(name=_name() + " and more"),
    _jobs(name="not " + _name()),
    _jobs(name=_name(block="soon")),
    _jobs(name="Observed: collector 5Collector payer block 9650000"),
    [{"name": "watch", "steps": [{"name": _name(), "conclusion": "success", "completed_at": "2026-12-05T10:00:00"}]}],
    [{"name": "watch", "steps": [{"name": _name(), "conclusion": "success", "completed_at": "yesterday"}]}],
])
def test_a_run_whose_observed_step_did_not_succeed_or_has_no_name_or_time_observed_nothing(jobs):
    assert wp.observation(_run(), jobs) is None


def test_a_runs_newest_observed_step_is_its_observation():
    jobs = _jobs(at=NOW - 900) + _jobs(at=NOW - 700, name=_name(block=9_650_010)) + _jobs(at=NOW - 800)
    seen = wp.observation(_run(), jobs)
    assert (seen["at"], seen["block"]) == (NOW - 700, 9_650_010)


# -- what the watch says of new announcements ------------------------------------------------------------------------

_SIX = "duplicate announcement, open cap, receipts, reconciliation, unexpected proxy, unknown announcement"


@pytest.mark.parametrize(("verdicts", "allowed", "blocked_by"), [
    ((ALLOWED,), "allowed", []),
    (("New announcements: blocked (open cap)",), "blocked", ["open cap"]),
    (("New announcements: blocked (duplicate announcement, unknown announcement)",), "blocked",
     ["duplicate announcement", "unknown announcement"]),
    ((f"New announcements: blocked ({_SIX})",), "blocked", _SIX.split(", ")),
    # No such step: a watch older than this rule. It says nothing, and nothing is allowed.
    ((), None, []),
    # A step that was skipped keeps its bare name: the report gave no verdict.
    ((("New announcements", "skipped"),), None, []),
    # Its whole name, and a step that succeeded.
    (((ALLOWED, "failure"),), None, []),
    (((ALLOWED, "skipped"),), None, []),
    (((ALLOWED, None),), None, []),
    (((ALLOWED, "cancelled"),), None, []),
    ((ALLOWED + " ",), None, []),
    ((ALLOWED + " and more",), None, []),
    (("New announcements: Allowed",), None, []),
    (("New announcements:allowed",), None, []),
    (("New announcements",), None, []),
    (("New announcements: ",), None, []),
    (("New announcements: blocked",), None, []),
    (("New announcements: blocked ()",), None, []),
    (("New announcements: blocked (something else)",), None, []),
    (("New announcements: blocked (open cap,receipts)",), None, []),
    (("New announcements: blocked (open cap, )",), None, []),
    (("New announcements: blocked (open cap) and more",), None, []),
    (("New announcements: allowed (open cap)",), None, []),
    # More than one: the strictest. One that blocks, or one that does not read, is enough.
    ((ALLOWED, ALLOWED), "allowed", []),
    ((ALLOWED, "New announcements: blocked (receipts)"), "blocked", ["receipts"]),
    (("New announcements: blocked (receipts)", ALLOWED), "blocked", ["receipts"]),
    (("New announcements: blocked (unexpected proxy)", "New announcements: blocked (open cap, receipts)"), "blocked",
     ["open cap", "receipts", "unexpected proxy"]),
    ((ALLOWED, ("New announcements", "skipped")), None, []),
    ((("New announcements: blocked (receipts)", "failure"), ALLOWED), None, []),
    (("New announcements: blocked (receipts)", "New announcements: whatever"), None, []),
])
def test_what_a_job_says_of_new_announcements(verdicts, allowed, blocked_by):
    steps = _jobs(verdicts=verdicts)[0]["steps"]
    said = [[step["name"], step["conclusion"]] for step in _said(*verdicts)]
    assert wp.verdict(steps) == {"new_announcements": allowed, "blocked_by": blocked_by, "verdict_steps": said}
    seen = wp.observation(_run(), _jobs(verdicts=verdicts))
    assert (seen["new_announcements"], seen["blocked_by"], seen["verdict_steps"]) == (allowed, blocked_by, said)
    assert (_refusal({**_reading(), "observation": {**seen, "at": NOW - 600}}) is None) is (allowed == "allowed")


def test_the_verdict_is_the_one_of_the_job_that_observed():
    # Another job's word on new announcements is not this observation's.
    elsewhere = {"name": "another", "steps": _said(ALLOWED)}
    seen = wp.observation(_run(), _jobs(verdicts=()) + [elsewhere])
    assert (seen["new_announcements"], seen["verdict_steps"]) == (None, [])
    seen = wp.observation(_run(), [elsewhere] + _jobs(verdicts=("New announcements: blocked (receipts)",)))
    assert (seen["new_announcements"], seen["blocked_by"]) == ("blocked", ["receipts"])
    # Two jobs observed: the verdict is read beside the newest observation.
    older = _jobs(at=NOW - 900, verdicts=(ALLOWED,))
    newer = _jobs(at=NOW - 700, verdicts=("New announcements: blocked (open cap)",))
    for jobs in (older + newer, newer + older):
        seen = wp.observation(_run(), jobs)
        assert (seen["at"], seen["new_announcements"], seen["blocked_by"]) == (NOW - 700, "blocked", ["open cap"])


def test_the_verdicts_name_is_the_expression_the_watch_was_given():
    # The contract, as the watch's side wrote it: one of two forms, the classes from a closed set.
    one = ("(duplicate announcement|open cap|receipts|reconciliation|unexpected proxy|unknown announcement)")
    contract = re.compile(rf"^New announcements: (allowed|blocked \({one}(, {one})*\))$")
    assert wp.VERDICT == "New announcements"
    assert wp.VERDICT_CLASSES == ("duplicate announcement", "open cap", "receipts", "reconciliation",
                                  "unexpected proxy", "unknown announcement") == tuple(sorted(wp.VERDICT_CLASSES))
    names = [ALLOWED, "New announcements", "New announcements: blocked", "New announcements: blocked ()",
             "New announcements: allowed\n", "new announcements: allowed", " New announcements: allowed",
             "New announcements: blocked (open cap, open cap)", "New announcements: blocked (receipts, open cap)"]
    names += [f"New announcements: blocked ({name})" for name in wp.VERDICT_CLASSES + ("debt", "Open cap")]
    names += [f"New announcements: blocked ({a}, {b})" for a in wp.VERDICT_CLASSES for b in wp.VERDICT_CLASSES]
    for name in names:
        assert (wp.VERDICT_NAME.fullmatch(name) is None) is (contract.fullmatch(name) is None), name
    assert sum(wp.VERDICT_NAME.fullmatch(name) is not None for name in names) == 1 + 6 + 36 + 2


# -- the newest observation ------------------------------------------------------------------------------------------


def _reader(jobs_by_run):
    asked = []

    def jobs_of(run_id):
        asked.append(run_id)
        return jobs_by_run[run_id]

    return jobs_of, asked


def test_the_newest_observation_is_the_one_whose_step_ended_last():
    runs = [_run(1, ended=NOW - 4000), _run(2, ended=NOW - 600), _run(3, ended=NOW - 100)]
    jobs_of, asked = _reader({1: _jobs(at=NOW - 4100), 2: _jobs(at=NOW - 660, name=_name(block=7)),
                              3: _jobs(conclusion="skipped")})
    seen = wp.newest_observation(runs, jobs_of, since=NOW - 3 * HOUR)
    assert (seen["run_id"], seen["at"], seen["block"]) == (2, NOW - 660, 7)
    # Read newest first by when each run ended, and no further than the first that observed: every step of an
    # older run ended before it.
    assert asked == [3, 2]


def test_a_run_that_ended_later_does_not_hide_a_younger_observation_of_a_run_that_ended_earlier():
    # Run 2 ended last, long after its own observation; run 1 ended before it and observed after it.
    runs = [_run(1, ended=NOW - 300), _run(2, ended=NOW - 100)]
    jobs_of, asked = _reader({1: _jobs(at=NOW - 330), 2: _jobs(at=NOW - 900)})
    seen = wp.newest_observation(runs, jobs_of, since=NOW - 3 * HOUR)
    assert (seen["run_id"], seen["at"]) == (1, NOW - 330) and asked == [2, 1]


def test_a_run_created_before_the_window_is_not_read():
    # Created one second before the window, and at its first second: both ended inside it.
    runs = [_run(1, created_at=wp._utc(NOW - 3 * HOUR - 1), ended=NOW - 3 * HOUR + 200),
            _run(2, created_at=wp._utc(NOW - 3 * HOUR), ended=NOW - 3 * HOUR + 100)]
    jobs_of, asked = _reader({1: _jobs(at=NOW - 3 * HOUR + 180), 2: _jobs(at=NOW - 3 * HOUR + 90)})
    assert wp.newest_observation(runs, jobs_of, since=NOW - 3 * HOUR)["run_id"] == 2 and asked == [2]
    assert wp.newest_observation(runs[:1], jobs_of, since=NOW - 3 * HOUR) is None and asked == [2]


def test_an_old_run_that_was_run_again_now_is_no_observation_and_is_not_read():
    # GitHub keeps a run's creation time and its commit when it is run again: what observes five minutes ago
    # is the watch of the commit main had forty hours ago, with today's variables.
    again = _run(1, ended=NOW - 300, created_at=wp._utc(NOW - 40 * HOUR), run_attempt=2)
    jobs_of, asked = _reader({1: _jobs(at=NOW - 330), 2: _jobs(at=NOW - 2000)})
    assert wp.newest_observation([again], jobs_of, since=NOW - 3 * HOUR) is None and asked == []
    # It hides nothing either: an older observation of a run of the window is the newest one.
    seen = wp.newest_observation([_run(2, ended=NOW - 1900), again], jobs_of, since=NOW - 3 * HOUR)
    assert (seen["run_id"], seen["at"]) == (2, NOW - 2000) and asked == [2]


def test_a_run_of_the_window_that_was_run_again_counts_for_its_last_attempt():
    again = _run(1, ended=NOW - 300, created_at=wp._utc(NOW - 2 * HOUR), run_attempt=2)
    jobs_of, asked = _reader({1: _jobs(at=NOW - 330), 2: _jobs(at=NOW - 2000)})
    seen = wp.newest_observation([_run(2, ended=NOW - 1900), again], jobs_of, since=NOW - 3 * HOUR)
    assert (seen["run_id"], seen["run_attempt"], seen["at"]) == (1, 2, NOW - 330) and asked == [1]
    assert seen["run_created_at"] == wp._utc(NOW - 2 * HOUR)


@pytest.mark.parametrize("created", [None, "yesterday", "2026-12-05T10:00:00", 0, ""])
def test_a_run_with_no_creation_time_that_reads_as_one_is_never_read(created):
    jobs_of, asked = _reader({1: _jobs(at=NOW - 330)})
    run = _run(1, ended=NOW - 300, created_at=created)
    assert wp.newest_observation([run], jobs_of, since=NOW - 3 * HOUR) is None and asked == []
    del run["created_at"]
    assert wp.newest_observation([run], jobs_of, since=NOW - 3 * HOUR) is None and asked == []


def test_runs_that_do_not_count_and_runs_with_no_end_are_never_read():
    runs = [_run(1, event="pull_request"), _run(2, head_branch="feat/x"), _run(3, updated_at="soon"),
            _run(4, updated_at=None), _run(5, head_repository={"full_name": "someone/reliquary"})]
    jobs_of, asked = _reader({})
    assert wp.newest_observation(runs, jobs_of, since=NOW - 3 * HOUR) is None and asked == []


def test_a_later_run_that_did_not_observe_does_not_hide_an_earlier_one_that_did():
    runs = [_run(1, ended=NOW - 5000), _run(2, ended=NOW - 1500), _run(3, ended=NOW - 20)]
    jobs_of, asked = _reader({1: _jobs(at=NOW - 5100), 2: _jobs(conclusion="failure"), 3: _jobs(conclusion="skipped")})
    assert wp.newest_observation(runs, jobs_of, since=NOW - 3 * HOUR)["run_id"] == 1 and asked == [3, 2, 1]


# -- whether a pass may announce -------------------------------------------------------------------------------------


def _reading(age=600.0, *, created=None, error=None, **said):
    """What was read at NOW, on a monotonic clock that then read 0: the watch observed ``age`` seconds earlier,
    in a run created ``created`` seconds earlier (the second its step ended, unless said)."""
    run = _run(77, created_at=wp._utc(NOW - (age if created is None else created)))
    seen = wp.observation(run, _jobs(at=NOW - age))
    seen.update(said)
    return {"read_at": NOW, "monotonic_at": 0.0, "github_at": NOW, "clock_skew_seconds": 0.0,
            "source": list(wp.RUNS_URLS), "observation": seen, "error": error}


def _refusal(reading, **kwargs):
    """Judged as the reading is made, unless ``elapsed`` says how long after on the host's boot clock; its wall
    clock went on as much, unless ``wall_elapsed`` says otherwise."""
    kwargs.setdefault("elapsed", 0.0)
    kwargs.setdefault("wall_elapsed", kwargs["elapsed"])
    return wp.refusal(reading, collector_coldkey=COLLECTOR, payer=PAYER, **kwargs)


def test_a_recent_observation_of_the_passs_collector_and_payer_lets_it_announce():
    assert _refusal(_reading()) is None
    # Less than three hours less the margin; and as old as the time passed since it was read.
    assert _refusal(_reading(age=3 * HOUR - 3)) is None
    assert _refusal(_reading(age=3 * HOUR - 3), elapsed=1.0) is not None
    # Both times are GitHub's and agree to seconds: an observation dated a little after its answers' Date counts.
    assert _refusal(_reading(age=-300.0)) is None


@pytest.mark.parametrize("elapsed", [None, -0.001, -5.0, float("nan"), float("inf"), "0", True])
def test_a_time_since_the_reading_that_is_not_known_announces_nothing(elapsed):
    # A young observation, a good reading: only the time passed since is missing, or is no time.
    assert _refusal(_reading(), elapsed=elapsed) == (
        "the time passed since the announcement watch was read is not known on this host's monotonic clock "
        f"({elapsed!r}): the age of its observation is not known")


def test_the_time_since_the_reading_has_no_default():
    for times in ({}, {"elapsed": 0.0}, {"wall_elapsed": 0.0}):
        with pytest.raises(TypeError):
            wp.refusal(_reading(), collector_coldkey=COLLECTOR, payer=PAYER, **times)
    assert wp.refusal(_reading(), collector_coldkey=COLLECTOR, payer=PAYER, elapsed=0, wall_elapsed=0) is None


def test_the_time_since_a_reading_is_counted_on_the_hosts_monotonic_clock_from_what_the_reading_says():
    assert wp.elapsed_since({"monotonic_at": 1000.0}, lambda: 1090.5) == 90.5
    assert wp.elapsed_since({"monotonic_at": 7}, lambda: 7) == 0.0
    # A timer that reads before the reading: said as it is, and refused (not a time from 0 on).
    assert wp.elapsed_since({"monotonic_at": 1000.0}, lambda: 990.0) == -10.0
    for unsaid in (None, {}, {"monotonic_at": None}, {"monotonic_at": "1000"}, {"monotonic_at": True}):
        assert wp.elapsed_since(unsaid, lambda: 5.0) is None
    # Asked of no timer, the host's boot clock answers.
    assert 0.0 <= wp.elapsed_since({"monotonic_at": wp.boot_clock()}) < 5.0


def test_the_runs_creation_is_judged_again_when_a_pass_is_about_to_announce():
    # Created 2 h 59 before the reading; its step ended ten minutes before it. Inside the window when read.
    reading = _reading(created=3 * HOUR - 60)
    seen = reading["observation"]
    assert seen["run_created_at"] == wp._utc(NOW - 3 * HOUR + 60)
    assert _refusal(reading) is None and _refusal(reading, elapsed=57.0) is None
    # A second later the run is three hours old, less the margin. Its step is not: the run's creation decides.
    why = (f"the announcement watch last observed at {seen['at_utc']} (block {seen['block']}, run 77) in a run "
           f"created at {seen['run_created_at']}: 3.00 hours ago, not less than 3 hours less a margin of 2 s")
    assert _refusal(reading, elapsed=58.0) == _refusal(reading, elapsed=60.0) == why
    assert "3.50 hours ago, not less than 3 hours" in _refusal(reading, elapsed=60.0 + 1800.0)
    # Counted on GitHub's clock, as the step's age is.
    assert _refusal({**reading, "github_at": NOW + 60}) == why
    assert _refusal({**reading, "github_at": NOW - 60}, elapsed=117.0) is None
    # An old step is said first: its run is older still.
    assert ": 3.00 hours ago, not less than 3 hours" in _refusal(_reading(age=3 * HOUR))
    assert "in a run created at" not in _refusal(_reading(age=3 * HOUR))


@pytest.mark.parametrize("unread", [None, "", "yesterday", "2026-12-04T17:15:22"])
def test_an_observation_whose_run_has_no_creation_time_that_reads_announces_nothing(unread):
    reading = _reading(run_created_at=unread)
    assert f"in a run whose creation time does not read ({unread!r})" in _refusal(reading)
    del reading["observation"]["run_created_at"]
    assert "in a run whose creation time does not read (None)" in _refusal(reading)


def test_the_age_is_counted_on_githubs_clock_not_on_the_hosts():
    # The host reads NOW. GitHub's answers are dated 200 s later: an observation 100 s short of three hours old
    # for the host is 100 s past them for GitHub, and nothing is announced.
    late = {**_reading(age=3 * HOUR - 100), "github_at": NOW + 200, "clock_skew_seconds": 200.0}
    assert "3.03 hours ago, not less than 3 hours" in _refusal(late)
    # Dated 200 s earlier: one 100 s past three hours for the host is 100 s short of them for GitHub.
    assert _refusal({**_reading(age=3 * HOUR + 100), "github_at": NOW - 200}) is None
    # The time the pass took since is added to GitHub's clock.
    assert _refusal({**_reading(age=3 * HOUR + 100), "github_at": NOW - 200}, elapsed=97.0) is None
    assert _refusal({**_reading(age=3 * HOUR + 100), "github_at": NOW - 200}, elapsed=98.0) is not None


def test_an_observation_counts_while_it_is_less_than_three_hours_old_less_a_margin_of_two_seconds():
    assert (wp.DATE_MARGIN_SECONDS, wp.CLOCK_TOLERANCE_SECONDS, wp.MAX_AGE_SECONDS) == (1.0, 1.0, 3 * 3600)
    # Read three seconds short of three hours old. The Date is in whole seconds and the two clocks may differ
    # by a second: 2.1 s short of three hours it counts, 2 s and 1.9 s short it does not.
    reading = _reading(age=3 * HOUR - 3)
    seen = reading["observation"]
    assert _refusal(reading, elapsed=0.9) is None
    for elapsed in (1.0, 1.1):
        assert _refusal(reading, elapsed=elapsed) == (
            f"the announcement watch last observed at {seen['at_utc']} (block {seen['block']}, run 77): 3.00 hours "
            "ago, not less than 3 hours less a margin of 2 s")
    # The run's creation has the same margin.
    reading = _reading(created=3 * HOUR - 3)
    assert _refusal(reading, elapsed=0.9) is None
    for elapsed in (1.0, 1.1):
        assert (f"in a run created at {wp._utc(NOW - 3 * HOUR + 3)}: 3.00 hours ago, not less than 3 hours less "
                "a margin of 2 s") in _refusal(reading, elapsed=elapsed)
    # The margin is on the expiry alone: the window a reading counts runs in, the clocks' bound and an observation
    # dated after the answers keep theirs.
    assert _refusal({**_reading(), "clock_skew_seconds": 300.0}) is None and _refusal(_reading(age=-300.0)) is None


def test_the_hosts_boot_clock_is_clock_boottime_where_there_is_one(monkeypatch):
    asked = []
    monkeypatch.setattr(time, "CLOCK_BOOTTIME", 7, raising=False)
    monkeypatch.setattr(time, "clock_gettime", lambda clock: asked.append(clock) or 123.5, raising=False)
    monkeypatch.setattr(time, "monotonic", lambda: pytest.fail("a clock that stops while the machine is suspended"))
    assert wp.boot_clock() == 123.5 and asked == [7]
    # Where there is none, the monotonic clock: the comparison with the wall clock stays.
    monkeypatch.delattr(time, "CLOCK_BOOTTIME")
    monkeypatch.setattr(time, "monotonic", lambda: 55.0)
    assert wp.boot_clock() == 55.0 and asked == [7]


def test_the_same_clock_anchors_a_reading_and_measures_its_age():
    # Handed no clock, a reading is anchored on the host's boot clock and its age is measured on the same one.
    assert wp.read_sync.__kwdefaults__["timer"] is wp.boot_clock
    assert wp.read_sync.__kwdefaults__["clock"] is time.time
    assert wp.elapsed_since.__defaults__ == (wp.boot_clock,)
    ticks = iter((2000.0, 2001.0, 2002.0, 2003.0, 2090.5))
    fetch, _ = _github({SCHEDULED: _fresh(), BY_HAND: {"workflow_runs": []},
                        wp.jobs_url(8): {"jobs": _jobs(at=NOW - 930)}})
    reading = wp.read_sync(fetch=fetch, timer=lambda: next(ticks), clock=lambda: NOW)
    assert reading["monotonic_at"] == 2000.0 and wp.elapsed_since(reading, lambda: next(ticks)) == 90.5


def test_a_reading_reads_its_two_clocks_itself_one_after_the_other_just_before_its_first_request():
    # Nothing hands it a time: a caller's, read before this reading had a thread to run in, would be older than
    # the boot clock read here by that wait.
    for function in (wp.read_sync, wp.read):
        kinds = {parameter.kind for parameter in inspect.signature(function).parameters.values()}
        assert kinds <= {inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.VAR_KEYWORD}
        assert "now" not in inspect.signature(function).parameters
    order = []
    answers, _ = _github({SCHEDULED: _fresh(), BY_HAND: {"workflow_runs": []},
                          wp.jobs_url(8): {"jobs": _jobs(at=NOW - 930)}})

    def wall():
        order.append("wall")
        return NOW

    def boot():
        order.append("boot")
        return 40.0

    def fetch(url):
        order.append("request")
        return answers(url)

    reading = wp.read_sync(fetch=fetch, timer=boot, clock=wall)
    assert order[:3] == ["wall", "boot", "request"] and order.count("wall") == 1
    assert (reading["read_at"], reading["monotonic_at"]) == (NOW, 40.0) and reading["error"] is None


def test_a_reading_that_waited_more_than_a_second_for_its_thread_is_anchored_when_it_starts():
    # The host's two clocks go on together, with no drift. The executor is busy: the reading's thread starts
    # two seconds after the pass asked for it.
    host = {"passed": 0.0}

    def wall():
        return NOW + host["passed"]

    def boot():
        return 5000.0 + host["passed"]

    class Busy(concurrent.futures.ThreadPoolExecutor):
        def submit(self, fn, /, *args, **kwargs):
            host["passed"] += 2.0
            return super().submit(fn, *args, **kwargs)

    fetch, _ = _github({SCHEDULED: _fresh(), BY_HAND: {"workflow_runs": []},
                        wp.jobs_url(8): {"jobs": _jobs(at=NOW - 930)}})

    async def asked_for_at_now():
        asyncio.get_running_loop().set_default_executor(Busy(max_workers=1))
        return await wp.read(fetch=fetch, timer=boot, clock=wall)

    reading = asyncio.run(asked_for_at_now())
    assert host["passed"] == 2.0 and reading["error"] is None and reading["observation"]["run_id"] == 8
    # Both clocks were read after the wait: neither is the instant the pass asked.
    assert (reading["read_at"], reading["monotonic_at"]) == (NOW + 2.0, 5002.0)
    # Judged at once, then half a minute later: the two clocks agree, and the pass may announce.
    for later in (0.0, 30.0):
        host["passed"] = 2.0 + later
        elapsed, passed_on_the_wall = wp.elapsed_since(reading, boot), wp.wall_since(reading, wall)
        assert elapsed == passed_on_the_wall == later
        assert wp.refusal(reading, collector_coldkey=COLLECTOR, payer=PAYER, elapsed=elapsed,
                          wall_elapsed=passed_on_the_wall) is None
    # Anchored when the pass asked, the wall clock would be two seconds older than the boot clock's start, past
    # the tolerance: every judgment of the pass would refuse.
    asked_at = {**reading, "read_at": NOW}
    assert "they differ by more than 1 s" in wp.refusal(
        asked_at, collector_coldkey=COLLECTOR, payer=PAYER, elapsed=wp.elapsed_since(asked_at, boot),
        wall_elapsed=wp.wall_since(asked_at, wall))


def test_the_time_since_a_reading_on_the_wall_clock_is_counted_from_the_instant_it_was_read():
    assert wp.wall_since({"read_at": NOW}, lambda: NOW + 12.25) == 12.25
    assert wp.wall_since({"read_at": NOW}, lambda: NOW - 3.0) == -3.0
    for unsaid in (None, {}, {"read_at": None}, {"read_at": "now"}, {"read_at": True}):
        assert wp.wall_since(unsaid, lambda: NOW) is None
    assert 0.0 <= wp.wall_since({"read_at": time.time()}) < 5.0


@pytest.mark.parametrize(("elapsed", "wall"), [
    (10.0, 10.9), (10.0, 9.1), (10.0, 11.0), (10.0, 9.0), (0.0, 1.0), (0.5, 0.0), (7200.0, 7200.75),
])
def test_the_two_clocks_may_differ_by_a_second_since_the_reading(elapsed, wall):
    assert _refusal(_reading(), elapsed=elapsed, wall_elapsed=wall) is None


@pytest.mark.parametrize(("elapsed", "wall"), [
    (10.0, 11.1),               # the wall clock was set forward, or the boot clock stopped
    (10.0, 8.9),                # the wall clock was set back
    (10.0, 3610.0),
    (0.0, 1.01),
    (4 * 3600.0, 10.0),         # the machine slept four hours and its wall clock did not follow
])
def test_clocks_that_differ_by_more_than_a_second_since_the_reading_announce_nothing_more(elapsed, wall):
    assert _refusal(_reading(), elapsed=elapsed, wall_elapsed=wall) == (
        f"{elapsed:.1f} s passed since the announcement watch was read on this host's monotonic clock and "
        f"{wall:.1f} s on its wall clock: they differ by more than 1 s (a clock was set, or the machine was "
        "suspended or restored). Nothing more is announced in this pass; the next one reads GitHub again")


@pytest.mark.parametrize("wall", [None, -0.001, -3590.0, float("nan"), float("inf"), "5", True])
def test_a_wall_clock_that_went_back_before_the_reading_or_does_not_read_announces_nothing_more(wall):
    assert _refusal(_reading(), elapsed=5.0, wall_elapsed=wall) == (
        "the time passed since the announcement watch was read is not known on this host's wall clock "
        f"({wall!r}; 5.0 s on its monotonic clock): the clock went back, or the reading does not say when it was "
        "made. Nothing more is announced in this pass; the next one reads GitHub again")


def test_a_boot_clock_that_went_back_since_the_pass_last_judged_announces_nothing_more():
    assert _refusal(_reading(), elapsed=30.0, earlier=30.0) is None
    assert _refusal(_reading(), elapsed=30.0, earlier=29.9) is None
    assert _refusal(_reading(), elapsed=30.0, earlier=None) is None
    assert _refusal(_reading(), elapsed=20.0, earlier=30.0) == (
        "this host's monotonic clock went back: 20.0 s after the announcement watch was read, and 30.0 s when "
        "this pass last judged it. Nothing more is announced in this pass; the next one reads GitHub again")


def test_a_machine_that_stood_still_four_hours_is_refused_for_the_age_of_what_it_read():
    # Both clocks went on four hours between the reading and the judgment (a suspended machine, under Linux):
    # they agree, and the observation is four hours and ten minutes old.
    why = _refusal(_reading(), elapsed=4 * HOUR)
    assert "4.17 hours ago, not less than 3 hours less a margin of 2 s" in why and "differ" not in why


@pytest.mark.parametrize("skew", [300.0, -300.0, 0.0, 300])
def test_githubs_clock_and_the_hosts_may_differ_by_five_minutes(skew):
    assert _refusal({**_reading(), "clock_skew_seconds": skew}) is None


@pytest.mark.parametrize(("changes", "why"), [
    ({"clock_skew_seconds": 301.0}, f"GitHub's clock ({wp._utc(NOW)}) was 301 s ahead of this host's when it "
                                    "answered, more than 300 s: one of the two clocks is wrong"),
    ({"clock_skew_seconds": -301.0}, f"GitHub's clock ({wp._utc(NOW)}) was 301 s behind this host's when it "
                                     "answered, more than 300 s: one of the two clocks is wrong"),
    ({"clock_skew_seconds": None}, "was not compared with this host's: one of the two clocks may be wrong"),
    ({"clock_skew_seconds": "none"}, "was not compared with this host's"),
    ({"clock_skew_seconds": False}, "was not compared with this host's"),
    ({"github_at": None}, "were read with no Date from GitHub: the age of its observation is not known"),
    ({"github_at": "Fri, 04 Dec 2026 21:02:15 GMT"}, "were read with no Date from GitHub"),
    ({"github_at": True}, "were read with no Date from GitHub"),
])
def test_a_reading_with_no_github_clock_or_one_far_from_the_hosts_announces_nothing(changes, why):
    assert why in _refusal({**_reading(), **changes})
    for key, said in (("github_at", "were read with no Date from GitHub"),
                      ("clock_skew_seconds", "was not compared with this host's")):
        reading = _reading()
        del reading[key]
        assert said in _refusal(reading)


@pytest.mark.parametrize(("reading", "why"), [
    (None, "the announcement watch's last observation was not read"),
    ({"read_at": NOW, "observation": None, "error": "HTTP 403 rate limit exceeded"},
     "the announcement watch's runs could not be read on GitHub: HTTP 403 rate limit exceeded"),
    # What could not be read is no observation, whatever was read beside it.
    (_reading(error="HTTP 502 Bad Gateway"),
     "the announcement watch's runs could not be read on GitHub: HTTP 502 Bad Gateway"),
    ({"read_at": NOW, "monotonic_at": 0.0, "github_at": NOW, "clock_skew_seconds": 0.0, "observation": None,
      "error": None},
     "no run of the announcement watch created on main in the last 3 hours observed the chain completely and "
     "wrote its report"),
    ({}, "the announcement watch's runs were read with no Date from GitHub"),
    (_reading(age=3 * HOUR), "3.00 hours ago, not less than 3 hours"),
    (_reading(age=26 * HOUR), "26.00 hours ago, not less than 3 hours"),
    (_reading(age=-301.0), f"301 s after GitHub's own clock ({wp._utc(NOW)}): its answers do not agree"),
    (_reading(payer="5AnotherPayer"),
     "collector 5Collector and payer 5AnotherPayer, not this pass's collector 5Collector and payer 5Payer"),
    (_reading(payer=None), "collector 5Collector and payer none, not this pass's collector 5Collector and payer 5Payer"),
    (_reading(collector="5AnotherCollector"),
     "collector 5AnotherCollector and payer 5Payer, not this pass's collector 5Collector and payer 5Payer"),
])
def test_anything_else_is_a_refusal_that_says_why(reading, why):
    said = _refusal(reading)
    assert said is not None and why in said


@pytest.mark.parametrize(("verdicts", "why"), [
    (("New announcements: blocked (unexpected proxy, unknown announcement)",),
     "(block 9650000, run 77) and blocks new announcements: unexpected proxy, unknown announcement. Read its "
     "report, and what it found, before anything is announced"),
    ((), "(block 9650000, run 77) and said nothing of new announcements: its run has no step named "
         "'New announcements: ...' (a watch older than this rule allows nothing)"),
    ((("New announcements", "skipped"),),
     "(block 9650000, run 77) and what it says of new announcements does not read: step 'New announcements' "
     "(skipped)"),
    ((ALLOWED, ("New announcements: blocked (receipts)", "failure")),
     "does not read: step 'New announcements: allowed' (success); step 'New announcements: blocked (receipts)' "
     "(failure)"),
])
def test_an_observation_that_does_not_allow_new_announcements_is_a_refusal_that_says_why(verdicts, why):
    seen = wp.observation(_run(77), _jobs(at=NOW - 600, verdicts=verdicts))
    said = _refusal({**_reading(), "observation": seen})
    assert said.startswith(f"the announcement watch last observed at {wp._utc(NOW - 600)} ") and why in said
    # What the observation holds is what decides, not one field of it.
    for changes in ({"new_announcements": "blocked", "blocked_by": []}, {"new_announcements": None},
                    {"new_announcements": "Allowed"}, {"new_announcements": True}):
        assert _refusal({**_reading(), "observation": {**_reading()["observation"], **changes}}) is not None
    seen = _reading()["observation"]
    del seen["new_announcements"]
    assert "does not read" in _refusal({**_reading(), "observation": seen})


def test_the_newest_observation_decides_and_an_older_one_that_allowed_does_not_make_it_good():
    blocked = {"jobs": _jobs(at=NOW - 230, verdicts=("New announcements: blocked (reconciliation)",))}
    answers = {SCHEDULED: {"workflow_runs": [_run(9, ended=NOW - 200), _run(8, ended=NOW - 3800)]},
               BY_HAND: {"workflow_runs": []}, wp.jobs_url(9): blocked,
               wp.jobs_url(8): {"jobs": _jobs(at=NOW - 3830)}}
    fetch, asked = _github(answers)
    reading = _read(fetch)
    assert (reading["observation"]["run_id"], reading["observation"]["new_announcements"]) == (9, "blocked")
    assert asked == [SCHEDULED, BY_HAND, wp.jobs_url(9)]
    assert "blocks new announcements: reconciliation" in _refusal(reading)
    # The other way round: the newest allows, whatever an older one found.
    answers[wp.jobs_url(9)], answers[wp.jobs_url(8)] = answers[wp.jobs_url(8)], blocked
    answers[wp.jobs_url(9)] = {"jobs": _jobs(at=NOW - 230)}
    fetch, _ = _github(answers)
    assert _refusal(_read(fetch)) is None


def test_a_refusal_names_the_observation_it_judged():
    said = _refusal(_reading(age=4 * HOUR, block=9_649_000))
    assert f"observed at {wp._utc(NOW - 4 * HOUR)} (block 9649000, run 77)" in said


def test_an_incomplete_newer_run_removes_burn_approval_and_preserves_the_payment_verdict():
    proof = {"hash": "0x" + "ab" * 32, "block": 9_649_000, "amount_rao": 10**10, "verdict": "approved"}
    report = _load("payout_watch_report")
    name = report.burn_name({"burn": proof})
    older = _run(8, ended=NOW - 3800)
    answers = {SCHEDULED: {"workflow_runs": [older]}, BY_HAND: {"workflow_runs": []},
               wp.jobs_url(8): {"jobs": _jobs(at=NOW - 3830, verdicts=(ALLOWED, name))}}
    fetch, _ = _github(answers)
    assert _read(fetch)["observation"]["burn"] == proof
    answers[SCHEDULED]["workflow_runs"].append(_run(9, ended=NOW - 200, conclusion="failure"))
    answers[wp.jobs_url(9)] = {"jobs": _jobs(conclusion="skipped")}
    reading = _read(fetch)
    assert "burn" not in reading["observation"]
    assert _refusal(reading) is None


def test_a_pass_with_no_payer_is_never_told_the_watch_watches_it():
    # Only a payer with a delay announces, so only such a pass asks: one that named no payer is refused.
    assert wp.refusal(_reading(payer=None), collector_coldkey=COLLECTOR, payer=None, elapsed=0.0,
                      wall_elapsed=0.0) is not None


def test_the_window_can_be_narrowed():
    # The margin is the same under another window.
    for age in (1798.0, 1800.0):
        assert _refusal(_reading(age=age), max_age=1800.0).endswith(
            "0.50 hours ago, not less than 0.5 hours less a margin of 2 s")
    assert _refusal(_reading(age=1797.0), max_age=1800.0) is None


# -- the reading on GitHub -------------------------------------------------------------------------------------------


def _read(fetch, **kwargs):
    """``read_sync`` at NOW, in no time: the host's clock is NOW when each answer arrives."""
    kwargs.setdefault("timer", lambda: 0.0)
    kwargs.setdefault("clock", lambda: NOW)
    return wp.read_sync(fetch=fetch, **kwargs)


def _github(answers, *, date=_date(), age=None):
    """A fetcher that answers each address from ``answers`` (an exception is raised) and records what was asked.
    Each answer comes with a ``Date`` header (``date``, GitHub's clock at NOW unless said) and an ``Age`` one
    (``age``); an answer given as a tuple says its own."""
    asked = []

    def fetch(url):
        asked.append(url)
        answer = answers[url]
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, tuple):
            return answer
        return answer, date, age

    return fetch, asked


SCHEDULED, BY_HAND = wp.RUNS_URLS


def test_the_runs_are_asked_one_list_per_event_on_main_finished_ones_only():
    base = "https://api.github.com/repos/reliquadotai/reliquary/actions/workflows/payout-watch.yml/runs"
    assert wp.RUNS_URLS == (f"{base}?branch=main&event=schedule&status=completed&per_page=20",
                            f"{base}?branch=main&event=workflow_dispatch&status=completed&per_page=20")
    assert wp.EVENTS == ("schedule", "workflow_dispatch")
    # The steps of a run's last attempt: a run that was run again counts for what it then observed.
    assert wp.jobs_url(41) == ("https://api.github.com/repos/reliquadotai/reliquary/actions/runs/41/jobs"
                               "?filter=latest&per_page=100")


def test_a_reading_holds_the_newest_observation_of_both_lists():
    by_hand = _run(9, ended=NOW - 200, event="workflow_dispatch")
    fetch, asked = _github({
        SCHEDULED: {"total_count": 2, "workflow_runs": [_run(8, ended=NOW - 900), _run(7, ended=NOW - 4500)]},
        BY_HAND: {"total_count": 1, "workflow_runs": [by_hand]},
        wp.jobs_url(9): {"jobs": _jobs(at=NOW - 230, name=_name(block=9_650_300))},
        wp.jobs_url(8): {"jobs": _jobs(at=NOW - 930)}})
    reading = _read(fetch)
    assert reading["error"] is None and reading["read_at"] == NOW and reading["source"] == [SCHEDULED, BY_HAND]
    assert reading["github_at"] == NOW
    assert (reading["observation"]["run_id"], reading["observation"]["event"], reading["observation"]["block"]) == (
        9, "workflow_dispatch", 9_650_300)
    assert asked == [SCHEDULED, BY_HAND, wp.jobs_url(9)]
    assert _refusal(reading) is None


def test_githubs_clock_is_the_latest_date_of_its_answers_and_the_window_is_counted_from_the_lists():
    answers = {SCHEDULED: ({"workflow_runs": [_run(8, ended=NOW - 900)]}, _date(NOW + 40), None),
               BY_HAND: ({"workflow_runs": []}, _date(NOW + 41), "0"),
               wp.jobs_url(8): ({"jobs": _jobs(at=NOW - 930)}, _date(NOW + 43), None)}
    fetch, _ = _github(answers)
    reading = _read(fetch)
    assert (reading["read_at"], reading["github_at"], reading["error"]) == (NOW, NOW + 43, None)
    assert reading["clock_skew_seconds"] == 43.0
    assert reading["observation"]["run_id"] == 8
    # The window goes back three hours from the Date of the lists, not from the host's clock: a run created
    # inside the host's window and before GitHub's is not read.
    created = NOW + 41 - 3 * HOUR
    for at, read in ((created, True), (created - 1, False)):
        answers[SCHEDULED] = ({"workflow_runs": [_run(8, ended=NOW - 900, created_at=wp._utc(at))]},
                              _date(NOW + 40), None)
        fetch, asked = _github(answers)
        assert (_read(fetch)["observation"] is not None) is read
        assert asked == [SCHEDULED, BY_HAND] + ([wp.jobs_url(8)] if read else [])


def test_the_two_clocks_are_compared_when_each_answer_arrives_not_when_the_reading_began():
    # The host's clock is 320 s ahead of GitHub's, and the first answer takes thirty seconds to come. Compared
    # with the clock the reading began at, every answer would look less than 300 s behind: within the bound.
    ticks = iter((0.0, 30.0, 40.0, 50.0))
    answers = {SCHEDULED: ({"workflow_runs": [_run(8, ended=NOW - 900)]}, _date(NOW - 290), None),
               BY_HAND: ({"workflow_runs": []}, _date(NOW - 280), None),
               wp.jobs_url(8): ({"jobs": _jobs(at=NOW - 930)}, _date(NOW - 270), None)}
    fetch, asked = _github(answers)
    reading = wp.read_sync(fetch=fetch, timer=lambda: next(ticks), clock=lambda: NOW)
    assert asked == [SCHEDULED, BY_HAND, wp.jobs_url(8)] and reading["error"] is None
    assert (reading["read_at"], reading["github_at"], reading["clock_skew_seconds"]) == (NOW, NOW - 270, -320.0)
    assert "was 320 s behind this host's when it answered, more than 300 s" in _refusal(reading)
    # The difference kept is the largest in size, whichever answer it is and whichever way it goes.
    for dates, kept in (((5, -40, 12), -40.0), ((5, 40, -12), 40.0), ((-7, 3, 6), -7.0)):
        answers = {SCHEDULED: ({"workflow_runs": [_run(8, ended=NOW - 900)]}, _date(NOW + dates[0]), None),
                   BY_HAND: ({"workflow_runs": []}, _date(NOW + dates[1]), None),
                   wp.jobs_url(8): ({"jobs": _jobs(at=NOW - 930)}, _date(NOW + dates[2]), None)}
        fetch, _ = _github(answers)
        assert _read(fetch)["clock_skew_seconds"] == kept
    # The time passed since is counted from before the first request was sent, not from the last answer.
    ticks = iter((1000.0, 1002.0, 1003.0, 1004.0, 1005.0))
    fetch, _ = _github({SCHEDULED: _fresh(), BY_HAND: {"workflow_runs": []},
                        wp.jobs_url(8): {"jobs": _jobs(at=NOW - 930)}})
    reading = wp.read_sync(fetch=fetch, timer=lambda: next(ticks), clock=lambda: NOW)
    assert reading["monotonic_at"] == 1000.0 and reading["observation"] is not None
    assert wp.elapsed_since(reading, lambda: 1004.0) == 4.0
    # With the module's own timer no time passes in a test worth a second.
    fetch, _ = _github({SCHEDULED: _fresh(), BY_HAND: {"workflow_runs": []},
                        wp.jobs_url(8): {"jobs": _jobs(at=NOW - 930)}})
    assert abs(wp.read_sync(fetch=fetch, clock=lambda: NOW)["clock_skew_seconds"]) < 1.0


@pytest.mark.parametrize(("date", "age", "error"), [
    (None, None, "ValueError: GitHub's answer carries no Date that reads as a time (None)"),
    ("", None, "ValueError: GitHub's answer carries no Date that reads as a time ('')"),
    ("yesterday", None, "ValueError: GitHub's answer carries no Date that reads as a time ('yesterday')"),
    ("2026-12-04T21:02:15Z", None,
     "ValueError: GitHub's answer carries no Date that reads as a time ('2026-12-04T21:02:15Z')"),
    ("Fri, 04 Dec 2026 21:02:15 -0000", None,
     "ValueError: GitHub's answer carries no Date that reads as a time ('Fri, 04 Dec 2026 21:02:15 -0000')"),
    (1_796_472_300, None, "ValueError: GitHub's answer carries no Date that reads as a time (1796472300)"),
    # An answer a cache held is dated when GitHub gave it to the cache, not now.
    (_date(), "37", "ValueError: GitHub's answer was held by a cache (Age '37'): it is neither fresh nor asked again"),
    (_date(), "soon", "ValueError: GitHub's answer was held by a cache (Age 'soon'): it is neither fresh nor asked "
                      "again"),
    (_date(), "", "ValueError: GitHub's answer was held by a cache (Age ''): it is neither fresh nor asked again"),
])
def test_an_answer_with_no_date_or_held_by_a_cache_is_no_reading(date, age, error):
    answers = {SCHEDULED: _fresh(), BY_HAND: {"workflow_runs": []}, wp.jobs_url(8): {"jobs": _jobs(at=NOW - 930)}}
    fetch, _ = _github(answers, date=date, age=age)
    reading = _read(fetch)
    assert (reading["observation"], reading["github_at"], reading["error"]) == (None, None, error)
    assert reading["clock_skew_seconds"] is None and "could not be read on GitHub" in _refusal(reading)
    assert reading["monotonic_at"] == 0.0           # a reading that failed says when it began all the same
    # One such answer among good ones is enough, whichever it is.
    for url in answers:
        fetch, _ = _github({**answers, url: (answers[url], date, age)})
        reading = _read(fetch)
        assert (reading["observation"], reading["github_at"], reading["error"]) == (None, None, error)


@pytest.mark.parametrize("age", [None, "0", " 0 ", 0])
def test_an_answer_github_gave_or_was_asked_again_for_is_read(age):
    fetch, _ = _github({SCHEDULED: _fresh(), BY_HAND: {"workflow_runs": []},
                        wp.jobs_url(8): {"jobs": _jobs(at=NOW - 930)}}, age=age)
    reading = _read(fetch)
    assert reading["error"] is None and reading["observation"]["run_id"] == 8 and reading["github_at"] == NOW


def test_an_answer_that_is_not_a_document_with_its_headers_is_no_reading():
    def fetch(url):
        return {"workflow_runs": []}

    reading = _read(fetch)
    assert reading["observation"] is None and reading["github_at"] is None
    assert reading["error"].startswith("ValueError:")


def test_a_run_listed_twice_is_read_once_and_what_is_not_a_run_is_skipped():
    run = _run(8, ended=NOW - 900)
    fetch, asked = _github({SCHEDULED: {"workflow_runs": [run, "not a run", None]},
                            BY_HAND: {"workflow_runs": [dict(run)]},
                            wp.jobs_url(8): {"jobs": _jobs(conclusion="failure")}})
    reading = _read(fetch)
    assert reading == {"read_at": NOW, "monotonic_at": 0.0, "github_at": NOW, "clock_skew_seconds": 0.0,
                       "source": [SCHEDULED, BY_HAND], "observation": None, "error": None}
    assert asked == [SCHEDULED, BY_HAND, wp.jobs_url(8)]


def _fresh(event="schedule"):
    return {"workflow_runs": [_run(8, ended=NOW - 900, event=event)]}


@pytest.mark.parametrize(("answers", "error"), [
    # The other list holds a fresh observation: with one list missing the newest observation is not known.
    ({SCHEDULED: _fresh(), BY_HAND: urllib.error.HTTPError(BY_HAND, 403, "rate limit exceeded", None, None)},
     "HTTP 403 rate limit exceeded"),
    ({SCHEDULED: urllib.error.HTTPError(SCHEDULED, 404, "Not Found", None, None), BY_HAND: _fresh()},
     "HTTP 404 Not Found"),
    ({SCHEDULED: _fresh(), BY_HAND: []}, "ValueError: the answer lists no runs for the event workflow_dispatch"),
    ({SCHEDULED: {"message": "Not Found"}, BY_HAND: _fresh()},
     "ValueError: the answer lists no runs for the event schedule"),
    ({SCHEDULED: {"workflow_runs": None}, BY_HAND: _fresh()},
     "ValueError: the answer lists no runs for the event schedule"),
    ({SCHEDULED: _fresh(), BY_HAND: OSError("the network is unreachable")}, "OSError: the network is unreachable"),
    ({SCHEDULED: _fresh(), BY_HAND: {"workflow_runs": []}, wp.jobs_url(8): {"message": "Not Found"}},
     "ValueError: the answer lists no jobs for run 8"),
    ({SCHEDULED: _fresh(), BY_HAND: {"workflow_runs": []},
      wp.jobs_url(8): urllib.error.HTTPError(wp.jobs_url(8), 502, "Bad Gateway", None, None)}, "HTTP 502 Bad Gateway"),
    ({SCHEDULED: _fresh(), BY_HAND: {"workflow_runs": []}, wp.jobs_url(8): TimeoutError("timed out")},
     "TimeoutError: timed out"),
])
def test_what_could_not_be_read_is_said_and_is_no_observation(answers, error):
    answers.setdefault(wp.jobs_url(8), {"jobs": _jobs(at=NOW - 930)})
    fetch, _ = _github(answers)
    reading = _read(fetch)
    assert reading["observation"] is None and reading["error"] == error
    assert "could not be read on GitHub" in _refusal(reading)


def test_only_runs_of_the_window_are_read_and_the_window_is_the_readers():
    fetch, asked = _github({SCHEDULED: {"workflow_runs": [_run(8, ended=NOW - 2 * HOUR)]},
                            BY_HAND: {"workflow_runs": []}, wp.jobs_url(8): {"jobs": _jobs(at=NOW - 2 * HOUR - 30)}})
    assert _read(fetch)["observation"]["run_id"] == 8
    assert _read(fetch, max_age=HOUR)["observation"] is None
    assert asked == [SCHEDULED, BY_HAND, wp.jobs_url(8), SCHEDULED, BY_HAND]


def test_a_test_reads_nothing_on_github():
    # tests/unit/conftest.py: the module's own fetcher is unreachable in a test, and the reading says so.
    reading = asyncio.run(wp.read())
    assert reading["observation"] is None and reading["error"] == "OSError: a test reads nothing on GitHub"


def test_github_is_asked_with_no_token_and_a_generic_client_name(monkeypatch, real_watch_http):
    asked = []

    class Answer(io.BytesIO):
        headers = {"Date": _date(NOW + 2), "Content-Type": "application/json"}

    def urlopen(request, timeout):
        asked.append((request, timeout))
        return Answer(json.dumps({"workflow_runs": []}).encode())

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    reading = asyncio.run(wp.read(timer=lambda: 0.0, clock=lambda: NOW))
    assert reading == {"read_at": NOW, "monotonic_at": 0.0, "github_at": NOW + 2, "clock_skew_seconds": 2.0,
                       "source": [SCHEDULED, BY_HAND], "observation": None, "error": None}
    assert [request.full_url for request, _ in asked] == [SCHEDULED, BY_HAND]
    for request, timeout in asked:
        headers = {name.lower(): value for name, value in request.header_items()}
        # No token; and no cache answers without asking GitHub again.
        assert headers == {"accept": "application/vnd.github+json", "x-github-api-version": "2022-11-28",
                           "cache-control": "no-cache", "user-agent": "reliquary-ledger"}
        assert request.get_method() == "GET" and timeout == wp.HTTP_TIMEOUT_SECONDS
    # The fetcher hands the answer's Date and Age as GitHub sent them.
    Answer.headers = {"Date": "Fri, 04 Dec 2026 21:02:15 GMT", "Age": "12"}
    assert wp.http_json(SCHEDULED) == ({"workflow_runs": []}, "Fri, 04 Dec 2026 21:02:15 GMT", "12")
    Answer.headers = {}
    assert wp.http_json(SCHEDULED) == ({"workflow_runs": []}, None, None)


# -- the contract with the watch's own scripts and workflow ----------------------------------------------------------


def test_the_reports_step_name_is_the_one_read_here():
    report = _load("payout_watch_report")
    watched = {"collector_coldkey": "5F3sa2TJAWMqDhXG6jhV4N8ko9SxwGy8TpaNS1repo5EYjQX",
               "payer": "5CiWjNaE54U8A47g4LbP4PzYkf7VxmMuKftNw7foqfyX2zP8", "head": 9_650_024}
    seen = wp.observation(_run(), _jobs(name=report.observed_name(watched)))
    assert (seen["collector"], seen["payer"], seen["block"]) == (
        watched["collector_coldkey"], watched["payer"], 9_650_024)
    assert wp.observation(_run(), _jobs(name=report.observed_name({**watched, "payer": None})))["payer"] is None


def test_the_heartbeat_and_the_pass_count_the_same_runs_the_same_step_and_the_same_age():
    heartbeat = _load("payout_watch_heartbeat")
    assert heartbeat.OBSERVED_NAME.pattern == wp.OBSERVED_NAME.pattern
    assert heartbeat.BRANCH == wp.BRANCH
    # The heartbeat reads one list per event too: the events it names are the ones counted here.
    assert tuple(heartbeat.EVENTS) == wp.EVENTS
    assert heartbeat.MAX_AGE.total_seconds() == wp.MAX_AGE_SECONDS == 3 * HOUR


def test_the_reports_verdict_is_the_one_read_here():
    report = _load("payout_watch_report")
    workflow = (ROOT / wp.WORKFLOW_PATH).read_text(encoding="utf-8")
    if not hasattr(report, "verdict_name"):
        # The watch writes its verdict with its own change. Until that is on this branch, the reader refuses
        # every observation (none carries the step), and this test holds nothing.
        assert wp.VERDICT not in workflow
        pytest.skip("the watch on this branch does not write what it says of new announcements yet")
    assert report.VERDICT == wp.VERDICT and tuple(report.VERDICT_CLASSES) == wp.VERDICT_CLASSES
    names = [ALLOWED, wp.VERDICT, f"{wp.VERDICT}: blocked", f"{wp.VERDICT}: blocked ()", f"{wp.VERDICT}: allowed "]
    names += [f"{wp.VERDICT}: blocked ({name})" for name in wp.VERDICT_CLASSES + ("debt",)]
    names += [f"{wp.VERDICT}: blocked ({a}, {b})" for a in wp.VERDICT_CLASSES for b in wp.VERDICT_CLASSES]
    for name in names:
        assert (report.VERDICT_NAME.fullmatch(name) is None) is (wp.VERDICT_NAME.fullmatch(name) is None), name
    # Every verdict the watch can give is named by the report as it is read here.
    assert tuple(importlib.import_module("reliquary.ledger.watch").BLOCKING_CLASSES) == wp.VERDICT_CLASSES
    said = {"allowed": (wp.ALLOWED, [])}
    for size in range(1, len(wp.VERDICT_CLASSES) + 1):
        for classes in itertools.combinations(wp.VERDICT_CLASSES, size):
            said[f"blocked ({', '.join(classes)})"] = (wp.BLOCKED, list(classes))
    assert len(said) == 64
    for verdict, (allowed, blocked_by) in said.items():
        read = wp.verdict([{"name": report.verdict_name({"new_announcements": verdict}), "conclusion": "success"}])
        assert (read["new_announcements"], read["blocked_by"]) == (allowed, blocked_by), verdict
    # No verdict, no step: the report names none, and no step is no leave to announce.
    assert report.verdict_name({"new_announcements": None}) is None
    assert wp.verdict([])["new_announcements"] is None
    # The workflow names the step from the report; skipped, it keeps a bare name that is no verdict.
    assert "name: ${{ steps.report.outputs.verdict_name || 'New announcements' }}" in workflow
    assert wp.VERDICT_NAME.fullmatch("New announcements") is None


def test_the_watchs_workflow_is_the_file_read_here_and_names_its_step_from_the_report():
    workflow = (ROOT / wp.WORKFLOW_PATH).read_text(encoding="utf-8")
    assert "- name: ${{ steps.report.outputs.observed_name || 'Observed' }}" in workflow
    assert "steps.report.outputs.observed == 'true'" in workflow
    # What starts it on main: its schedule, or a person.
    assert "\n  schedule:\n" in workflow and "\n  workflow_dispatch:" in workflow
