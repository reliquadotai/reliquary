"""Say when the payout announcement watch has stopped watching: a watch that does not run says nothing, and
neither does one that fails, run after run, before it has read the chain and written its report.

Run by ``.github/workflows/payout-watch-heartbeat.yml``, hourly, with the workflow's own token. It reads the last
runs of ``payout-watch.yml`` (``gh run list --json``) and, newest first, the steps of each finished one
(``gh run view --json jobs``) until it finds one that observed: its ``Observed`` step succeeded. That step runs only
when the watch read the chain's head and its report was written, whatever the watch found, so a run red with an
alert observed, and a run red because its install, the watch or the report failed did not. It writes a result in the
watch's own shape, so ``scripts/payout_watch_report.py`` reports it in the same issue:

- the newest run that observed is younger than ``MAX_AGE``, and fewer than ``MAX_MISSES`` finished runs came after
  it without observing: 0;
- otherwise: 2, "cannot read", with the last run that observed. A watch disabled by hand or by GitHub (a schedule
  stops after 60 days without activity in the repository), a schedule that GitHub stopped starting, a run that
  never finishes, and runs that fail before their report (install, crash, the report itself) all end here.

Its line changes only when the last run that observed changes, so the issue is commented once, not every hour; the
heartbeat's own run stays red meanwhile. It cannot say anything when GitHub Actions itself does not run, or when
the repository's issues cannot be written (docs/runbooks/collector-payouts.md, "The announcement watch").

``gh run list --workflow payout-watch.yml --limit 20 --json createdAt,status,conclusion,databaseId |
python scripts/payout_watch_heartbeat.py <now ISO-8601> > watch.json``; the exit code is the result's.
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timedelta
from typing import Callable

MAX_AGE = timedelta(hours=3)
MAX_MISSES = 3
# The step of payout-watch.yml that runs only once the watch read the chain and its report was written.
OBSERVED = "Observed"


def _when(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def observed(jobs: list[dict]) -> bool:
    """Whether a run's jobs (``gh run view --json jobs``) include the ``Observed`` step, succeeded."""
    return any(step.get("name") == OBSERVED and step.get("conclusion") == "success"
               for job in jobs or () for step in job.get("steps") or ())


def _jobs(run_id: int) -> list[dict]:
    out = subprocess.run(["gh", "run", "view", str(run_id), "--json", "jobs"], check=True, capture_output=True,
                         text=True, timeout=60).stdout
    return json.loads(out).get("jobs") or []


def heartbeat(runs: list[dict], now: datetime, jobs_of: Callable[[int], list[dict]] = _jobs, *,
              max_age: timedelta = MAX_AGE, max_misses: int = MAX_MISSES) -> tuple[int, dict]:
    """(exit code, a result in the watch's shape) from the watch's last runs, newest first or not."""
    # Finished runs only: one in progress has said nothing yet (a stuck one ages out). Skipped runs are a fork's.
    finished = sorted((r for r in runs if r.get("status") == "completed" and r.get("conclusion") != "skipped"),
                      key=lambda r: _when(r["createdAt"]), reverse=True)
    last, misses = None, 0
    try:
        for run in finished:
            if observed(jobs_of(run["databaseId"])):
                last = run
                break
            misses += 1
    except Exception as error:  # noqa: BLE001 - whatever stops the reading is said, never silent
        return 2, {"head": None, "unread": [f"the heartbeat could not read the watch's runs: {error}"]}
    if last is not None and now - _when(last["createdAt"]) <= max_age and misses < max_misses:
        after = f"; {misses} finished run(s) since did not" if misses else ""
        return 0, {"head": None, "notes": [f"the watch last observed in its run of {last['createdAt']}{after}"]}
    since = f"since its run of {last['createdAt']}" if last is not None else "in any finished run on record"
    return 2, {"head": None, "unread": [
        f"the announcement watch has not read the chain and written its report {since}: nothing is watching the "
        "payer's announcements. Its runs since then failed before that (the install, a crash, the report itself), "
        f"were cancelled, or did not start; {max_misses} finished runs in a row, or "
        f"{int(max_age.total_seconds() // 3600)} hours, raise this. Read payout-watch.yml's last run, check that it "
        "is enabled and its repository variables are set, then run it by hand"]}


def main(argv: list[str], stdin=sys.stdin, stdout=sys.stdout, jobs_of: Callable[[int], list[dict]] = _jobs) -> int:
    now = _when(argv[0])
    try:
        runs = json.loads(stdin.read() or "[]")
    except ValueError:
        runs = []
    code, result = heartbeat(runs if isinstance(runs, list) else [], now, jobs_of)
    stdout.write(json.dumps(result, sort_keys=True))
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
