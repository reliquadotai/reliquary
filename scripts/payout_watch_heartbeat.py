"""Say when the payout announcement watch has stopped running: a watch that does not run says nothing.

Run by ``.github/workflows/payout-watch-heartbeat.yml``, hourly, with the workflow's own token. It
reads the last runs of ``payout-watch.yml`` (``gh run list --json``) and writes a result in the
watch's own shape, so ``scripts/payout_watch_report.py`` reports it in the same issue:

- the newest run that read something (finished, success or failure) is younger than ``MAX_AGE``: 0;
- otherwise: 2, "cannot read", with when the watch last ran. A watch disabled by hand or by GitHub
  (a schedule stops after 60 days without activity in the repository), a schedule that GitHub stopped
  starting, or a run that never finishes all end here.

It cannot say anything when GitHub Actions itself does not run (docs/runbooks/collector-payouts.md,
"The announcement watch", says what would cover that).

``gh run list --workflow payout-watch.yml --limit 20 --json createdAt,status,conclusion,databaseId |
python scripts/payout_watch_heartbeat.py <now ISO-8601> > watch.json``; the exit code is the result's.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta

MAX_AGE = timedelta(hours=3)
RAN = ("success", "failure")


def _when(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def heartbeat(runs: list[dict], now: datetime, *, max_age: timedelta = MAX_AGE) -> tuple[int, dict]:
    """(exit code, a result in the watch's shape) from the watch's last runs, newest first or not."""
    ran = sorted((r for r in runs if r.get("status") == "completed" and r.get("conclusion") in RAN),
                 key=lambda r: _when(r["createdAt"]), reverse=True)
    if ran and now - _when(ran[0]["createdAt"]) <= max_age:
        return 0, {"head": None, "notes": [f"the watch last ran at {ran[0]['createdAt']}"]}
    last = f"last ran at {ran[0]['createdAt']}" if ran else "has no finished run on record"
    return 2, {"head": None, "unread": [
        f"the announcement watch {last}, more than {int(max_age.total_seconds() // 3600)} hours before "
        f"{now.isoformat(timespec='seconds')}: nothing is watching the payer's announcements. Check that "
        "payout-watch.yml is enabled and its repository variables are set, then run it by hand"]}


def main(argv: list[str], stdin=sys.stdin, stdout=sys.stdout) -> int:
    now = _when(argv[0])
    try:
        runs = json.loads(stdin.read() or "[]")
    except ValueError:
        runs = []
    code, result = heartbeat(runs if isinstance(runs, list) else [], now)
    stdout.write(json.dumps(result, sort_keys=True))
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
