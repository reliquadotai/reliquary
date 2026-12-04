"""Say when the payout announcement watch has stopped watching: a watch that does not run says nothing, and
neither does one that fails, run after run, before it has read the chain and written its report.

Run by ``.github/workflows/payout-watch-heartbeat.yml``, hourly, with the workflow's own token. It reads the last
runs of ``payout-watch.yml`` on ``main`` (``gh run list --json``), started by its schedule or by hand: a run started
by hand from another branch runs other code, and so does a pull request's run, whose workflow file is the pull
request's own (a fork's branch may be called ``main``); neither counts, as an observation or as a miss. Finished
runs are taken newest first by when their last attempt ended (``updatedAt``), so an old run re-run now is placed now,
not when it was first created. For each, the steps of its last attempt (``gh run view --json jobs``), until one that
observed (its ``Observed`` step succeeded) within the window: the run created (``createdAt``) and its step ended both
less than ``MAX_AGE`` ago. A re-run keeps its run's creation time and commit: re-running an old run runs old code, and
its observation renews nothing, and it is no miss either, observed or not. A step with no readable end time (none,
one that cannot be read, or one without its zone) does not count: in a run created within the window it is a miss,
in one created before it, neutral like any re-run. That step runs only after a complete observation whose
report was written to the issue (scripts/payout_watch_report.py, ``complete``): the chain's head and everything else
read, whatever the watch found.
A run red with an anomaly found observed; a run whose checkout, install or watch failed, that ran out of time, that
read only part of what it had to, or whose report was not written did not. The observation's time is when that step
finished, and its name says what was watched: ``Observed: collector <SS58> payer <SS58 or none> block <head>``
(``observation``, for the payout pass's guard too). It writes a result in the watch's own shape, so
``scripts/payout_watch_report.py`` reports it in the same issue:

- the newest observation in the window (its run created, and its step ended, less than ``MAX_AGE`` ago), and fewer
  than ``MAX_MISSES`` finished runs came after it without observing: 0;
- otherwise: 2, "cannot read", with the last observation. A watch disabled by hand or by GitHub (a schedule stops
  after 60 days without activity in the repository), a schedule that GitHub stopped starting, a run that never
  finishes, and runs that do not observe all end here.

Its line changes only when the last observation changes, so the issue is commented once, not every hour; the
heartbeat's own run stays red meanwhile. It cannot say anything when GitHub Actions itself does not run, or when
the repository's issues cannot be written (docs/runbooks/collector-payouts.md, "The announcement watch").

``gh run list --workflow payout-watch.yml --branch main --event <schedule, then workflow_dispatch> --limit 20 --json
createdAt,updatedAt,status,conclusion,databaseId,headBranch,event,attempt``, once per event, its lists one after the
other ``| python scripts/payout_watch_heartbeat.py <now ISO-8601> > watch.json``; the exit code is the result's. One
list per event: with one list, twenty runs of other events would fill its limit before the filter here, and push an
observation out of it. Anything but exactly one readable list per event is said as unreadable, never taken as no run.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from datetime import datetime, timedelta
from typing import Callable

MAX_AGE = timedelta(hours=3)
MAX_MISSES = 3
# The only branch whose runs count: the watch reviewed and merged, the one the schedule runs.
BRANCH = "main"
# The only events whose runs count: they run the workflow file of ``main`` itself. A ``pull_request`` run runs the pull
# request's copy, which can name any step anything.
EVENTS = ("schedule", "workflow_dispatch")
# The step of payout-watch.yml that runs only once the watch observed completely and its report was written, named
# by the report (scripts/payout_watch_report.py, ``observed_name``).
OBSERVED = "Observed"
OBSERVED_NAME = re.compile(r"Observed: collector (?P<collector>\S+) payer (?P<payer>\S+) block (?P<block>\d+)")
_SPACE = re.compile(r"\s*")


def _when(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def observation(jobs: list[dict]) -> dict | None:
    """What a run's succeeded ``Observed`` step says (``gh run view --json jobs``): when it ended (``at``), the
    collector and the payer watched (``None``: no payer) and the finalized block. None: it did not observe."""
    for job in jobs or ():
        for step in job.get("steps") or ():
            named = OBSERVED_NAME.fullmatch(str(step.get("name") or ""))
            if named and step.get("conclusion") == "success":
                payer = named["payer"]
                return {"at": step.get("completedAt") or "", "collector": named["collector"],
                        "payer": None if payer == "none" else payer, "block": int(named["block"])}
    return None


def _time(text) -> datetime | None:
    """A time GitHub wrote, with its zone; None when there is none or it cannot be read."""
    try:
        when = _when(text) if isinstance(text, str) and text else None
    except ValueError:
        return None
    return when if when is not None and when.tzinfo is not None else None


def _ended(run: dict) -> datetime:
    return _when(run.get("updatedAt") or run["createdAt"])


def _jobs(run_id: int) -> list[dict]:
    out = subprocess.run(["gh", "run", "view", str(run_id), "--json", "jobs"], check=True, capture_output=True,
                         text=True, timeout=60).stdout
    return json.loads(out).get("jobs") or []


def heartbeat(runs: list[dict], now: datetime, jobs_of: Callable[[int], list[dict]] = _jobs, *,
              max_age: timedelta = MAX_AGE, max_misses: int = MAX_MISSES) -> tuple[int, dict]:
    """(exit code, a result in the watch's shape) from the watch's last runs, newest first or not."""
    # Finished runs of main's own workflow file only: one in progress has said nothing yet (a stuck one ages out);
    # skipped runs are a fork's; another branch's run, or a pull request's, is another code. Newest first by when the
    # last attempt ended.
    finished = sorted((r for r in runs if r.get("headBranch") == BRANCH and r.get("event") in EVENTS
                       and r.get("status") == "completed" and r.get("conclusion") != "skipped"),
                      key=_ended, reverse=True)
    # The newest observation in the window, and the newest of any age (for what is said when none is in it).
    fresh, newest, misses = None, None, 0
    try:
        for run in finished:
            # Past the window and an observation already read: no older run was created within it.
            if newest is not None and now - _ended(run) > max_age:
                break
            created = now - _when(run["createdAt"]) <= max_age
            seen = observation(jobs_of(run["databaseId"]))
            if seen is None:
                # A run created before the window (an old run re-run) runs old code: no miss either, observed or not.
                if created:
                    misses += 1
                continue
            # When the step finished. A step with no readable end time does not count: in a run created within the
            # window it is a miss, like a run that did not observe; in one created before it, neutral.
            ended = _time(seen["at"])
            if ended is None:
                if created:
                    misses += 1
                continue
            newest = newest or (seen["at"], seen, run)
            if created and now - ended <= max_age:
                fresh = (seen["at"], seen, run)
                break
    except Exception as error:  # noqa: BLE001 - whatever stops the reading is said, never silent
        return 2, {"head": None, "unread": [f"the heartbeat could not read the watch's runs: {error}"]}
    if fresh is not None and misses < max_misses:
        last, seen, _ = fresh
        after = f"; {misses} finished run(s) since did not" if misses else ""
        return 0, {"head": None, "notes": [
            f"the watch last observed at {last}, block {seen['block']}, collector {seen['collector']}, "
            f"payer {seen['payer'] or 'none'}{after}"]}
    last, _, run = fresh or newest or (None, None, None)
    since = f"since {last}" if last is not None else "in any finished run on record"
    # An observation in the window that does not count: its run was created before it (an old run re-run).
    if fresh is None and last is not None and now - _when(last) <= max_age < now - _when(run["createdAt"]):
        since += (f" (that observation's run was created at {run['createdAt']}, outside the window: a re-run keeps "
                  "its run's creation time and commit, and renews nothing)")
    return 2, {"head": None, "unread": [
        f"the announcement watch on {BRANCH} has not observed the chain completely and written its report {since}: "
        "nothing is watching the payer's announcements. Its runs since then failed before that (checkout, install, a "
        "crash, a read left incomplete, the report itself), were cancelled, or did not start; "
        f"{max_misses} finished runs in a row, or "
        f"{int(max_age.total_seconds() // 3600)} hours, raise this. Read payout-watch.yml's last run, check that it "
        "is enabled and its repository variables are set, then run it by hand"]}


def _lists(text: str) -> list[dict] | None:
    """The runs of the JSON lists in ``text``, one per event of ``EVENTS`` and in that order (one ``gh run list``
    each), each run once. None unless there are exactly that many lists: a ``gh run list`` that failed writes a string
    instead (payout-watch-heartbeat.yml), and one that wrote nothing leaves a list missing, so a partial read is never
    taken for the whole, even when what was read holds a fresh observation."""
    decoder, runs, seen = json.JSONDecoder(), [], set()
    at, read = _SPACE.match(text).end(), 0
    try:
        while at < len(text):
            value, at = decoder.raw_decode(text, at)
            at, read = _SPACE.match(text, at).end(), read + 1
            if not isinstance(value, list):
                return None
            for run in value:
                key = run.get("databaseId") if isinstance(run, dict) else None
                if isinstance(run, dict) and (key is None or key not in seen):
                    seen.add(key)
                    runs.append(run)
    except ValueError:
        return None
    return runs if read == len(EVENTS) else None


def main(argv: list[str], stdin=sys.stdin, stdout=sys.stdout, jobs_of: Callable[[int], list[dict]] = _jobs) -> int:
    now = _when(argv[0])
    runs = _lists(stdin.read())
    if runs is None:
        code, result = 2, {"head": None, "unread": [
            "the heartbeat could not read the watch's runs: a `gh run list` failed, wrote nothing or did not answer "
            "a list"]}
    else:
        code, result = heartbeat(runs, now, jobs_of)
    stdout.write(json.dumps(result, sort_keys=True))
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
