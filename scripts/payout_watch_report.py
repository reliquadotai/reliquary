"""Turn one run of the payout announcement watch into an alert people see: a GitHub issue.

Run by ``.github/workflows/payout-watch.yml`` after ``python -m reliquary.ledger.watch --json``, with
the workflow's own token (``GH_TOKEN``): no other secret. One issue labelled ``payout-watch`` holds
the alerts:

- something wrong, or the watch could not read: the issue is opened, or commented when what it says
  changed since its last comment; the run then fails, so GitHub notifies as for any failed run;
- all clear while the issue is open: one comment says so. A person reads it and closes the issue.

A run that printed no result (an install that failed, a crash before the watch printed) is "cannot read",
whatever its exit code: a crash exits 1, and is not an alert the watch found. The script exits 0 once the issue says
what it must, and 1 only when it cannot write it: the workflow fails the run in a later step while something is
wrong. Under GitHub Actions it also writes ``observed=true`` to the step's outputs once the issue is written, and only
for a complete observation: the watch read the chain's head and everything it had to read (code 0, or 1 with an
anomaly found), nothing left unread, for a named collector. That is the ``Observed`` step the heartbeat counts
(scripts/payout_watch_heartbeat.py); an incomplete read, a refusal to run or no result never counts. With it,
``observed_name`` names that step with what was watched, for whoever reads the run without a token (the heartbeat,
the payout pass's guard): ``Observed: collector <SS58> payer <SS58 or none> block <finalized head>``. Beside it,
``verdict_name`` names a second step with what that observation leaves the payout pass free to do:
``New announcements: allowed``, or ``New announcements: blocked (<classes>)`` with the classes of what blocks it
(``VERDICT_CLASSES``, sorted, each once). It is written only for a complete observation whose result carries a verdict
of that form (``new_announcements``, ``reliquary.ledger.watch.Watch.verdict``): without it, the pass announces nothing.

``python scripts/payout_watch_report.py <watch.json> <exit code> <run url>``
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys

LABEL = "payout-watch"
TITLES = {1: "ALERT", 2: "CANNOT READ", 64: "MISCONFIGURED"}
NO_RESULT = "the run printed no result: it stopped before (an install that failed, a crash)"
OBSERVED = "Observed"
# The verdict step's name and the closed set of the classes that block new announcements, in their order: the
# contract with the payout pass's guard (reliquary.ledger.watch.BLOCKING_CLASSES holds the same).
VERDICT = "New announcements"
VERDICT_CLASSES = ("duplicate announcement", "open cap", "receipts", "reconciliation", "unexpected proxy",
                   "unknown announcement")
_CLASS = "|".join(VERDICT_CLASSES)
VERDICT_NAME = re.compile(rf"{VERDICT}: (allowed|blocked \(({_CLASS})(, ({_CLASS}))*\))")
BURN_NAME = re.compile(r"Burn transfer: 0x[0-9a-f]{64} block [1-9][0-9]{0,11} "
                       r"amount [1-9][0-9]{0,19} (approved|rejected)")
# An SS58 address: base58, no space or line break, so a step name and an output line stay one line.
SS58 = re.compile(r"[1-9A-HJ-NP-Za-km-z]{46,48}")


def _digest(watch: dict) -> str:
    lines = sorted([*watch.get("alerts", []), *watch.get("unread", [])])
    return hashlib.sha256(json.dumps(lines).encode()).hexdigest()[:16]


def body(watch: dict, code: int, run_url: str) -> str:
    what = TITLES.get(code, f"exit {code}")
    at = f" at finalized block {watch['head']}" if watch.get("head") is not None else ""
    lines = [f"**{what}**{at} ({watch.get('announcements', 0)} announcement(s) standing, "
             f"{watch.get('open_alpha', 0)} alpha open and published). [The run]({run_url}).", ""]
    lines += [f"- cannot read: {line}" for line in watch.get("unread", [])]
    lines += [f"- {line}" for line in watch.get("alerts", [])]
    if code == 1:
        lines += ["", "An announcement can be executed by anyone once its delay has passed. To stop one, the "
                      "collector's coldkey signs `Proxy.reject_announcement` (or removes the payer's proxy) before "
                      "then. See docs/runbooks/collector-payouts.md, \"The announcement watch\"."]
    elif code == 64:
        lines += ["", "The watch did not run. With a payer, its receipts' address, its ceiling and the bucket key "
                      "it recomputes the plan with are set with it: PAYOUT_WATCH_PAYER, PAYOUT_WATCH_RECEIPTS_URL, "
                      "PAYOUT_WATCH_MAX_OPEN and the secret PAYOUT_WATCH_R2_BUNDLE (until it is set, the "
                      "PAYOUT_WATCH_R2_* secrets), as "
                      "docs/runbooks/collector-payouts.md, \"The announcement watch\", says."]
    lines += ["", f"<!-- payout-watch:{_digest(watch)} -->"]
    return "\n".join(lines)


def plan(watch: dict, code: int, run_url: str, issue: dict | None) -> list[tuple[str, ...]]:
    """What to do: ``("create", title, body)``, ``("comment", number, body)``, or nothing."""
    if code == 0:
        last = ((issue or {}).get("comments") or [{}])[-1].get("body") or ""
        if issue and not last.startswith("Clear"):
            return [("comment", issue["number"], f"Clear at finalized block {watch.get('head')}: nothing wrong. "
                                                  f"[The run]({run_url}). Close this issue once it is understood.")]
        return []
    text = body(watch, code, run_url)
    if issue is None:
        at = f" at block {watch['head']}" if watch.get("head") is not None else ""
        title = f"Payout watch: {TITLES.get(code, f'exit {code}')}{at}"
        return [("create", title, text)]
    # Said already, in the issue's last word: the run still fails, nothing is repeated.
    comments = issue.get("comments") or []
    last = (comments[-1].get("body") if comments else issue.get("body")) or ""
    if f"<!-- payout-watch:{_digest(watch)} -->" in last:
        return []
    return [("comment", issue["number"], text)]


def _address(value) -> bool:
    return isinstance(value, str) and bool(SS58.fullmatch(value))


def complete(watch: dict, code: int) -> bool:
    """Whether a run observed everything it had to: the chain's head, and nothing left unread, for a named collector
    (and payer, if any). An anomaly found counts (code 1); an incomplete read (2, or 1 with something unread), a
    refusal to run (64) or no result does not."""
    return (code in (0, 1) and isinstance(watch.get("head"), int) and not watch.get("unread")
            and _address(watch.get("collector_coldkey")) and (watch.get("payer") is None or _address(watch["payer"])))


def observed_name(watch: dict) -> str:
    """The Observed step's name for a complete observation: what was watched, at which block."""
    payer = watch.get("payer") or "none"
    return f"{OBSERVED}: collector {watch['collector_coldkey']} payer {payer} block {watch['head']}"


def verdict_name(watch: dict) -> str | None:
    """The verdict step's name for a complete observation, ``New announcements: allowed`` or ``New announcements:
    blocked (<classes>)``; None when the observation is not complete, or its result carries no verdict of exactly that
    form (classes known, sorted, each once): then no step is written, and the pass announces nothing."""
    said = watch.get("new_announcements")
    if not isinstance(said, str):
        return None
    name = f"{VERDICT}: {said}"
    if not VERDICT_NAME.fullmatch(name):
        return None
    if said != "allowed":
        classes = said[len("blocked ("):-1].split(", ")
        if classes != [c for c in VERDICT_CLASSES if c in classes]:
            return None
    return name


def burn_name(watch: dict) -> str | None:
    proof = watch.get("burn")
    if not isinstance(proof, dict):
        return None
    name = (f"Burn transfer: {proof.get('hash')} block {proof.get('block')} "
            f"amount {proof.get('amount_rao')} {proof.get('verdict')}")
    return name if BURN_NAME.fullmatch(name) else None


def _gh(*args: str) -> str:
    return subprocess.run(["gh", *args], check=True, capture_output=True, text=True).stdout


def main(argv: list[str]) -> int:
    # No code: the watch did not run (its install failed). No result: it did not finish (a crash exits 1). Both are
    # "cannot read", never "clear" and never an alert the watch found.
    path, code, run_url = argv[0], int(argv[1]) if argv[1].strip() else 2, argv[2]
    try:
        with open(path) as handle:
            watch = json.load(handle)
        if not isinstance(watch, dict):
            raise ValueError("not a result")
    except (OSError, ValueError):
        watch, code = {"unread": [NO_RESULT]}, 2
    found = json.loads(_gh("issue", "list", "--label", LABEL, "--state", "open", "--json", "number", "--limit", "1")
                       or "[]")
    issue = json.loads(_gh("issue", "view", str(found[0]["number"]), "--json", "number,body,comments")) \
        if found else None
    for action in plan(watch, code, run_url, issue):
        if action[0] == "create":
            _gh("label", "create", LABEL, "--color", "B60205", "--force",
                "--description", "the payout announcement watch found something")
            _gh("issue", "create", "--title", action[1], "--label", LABEL, "--body", action[2])
        else:
            _gh("issue", "comment", str(action[1]), "--body", action[2])
    # Written only once the issue says what it must: what the heartbeat counts as a run that watched.
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as outputs:
            if complete(watch, code):
                outputs.write(f"observed=true\nobserved_name={observed_name(watch)}\n")
                verdict = verdict_name(watch)
                if verdict is not None:
                    outputs.write(f"verdict_name={verdict}\n")
                burn = burn_name(watch)
                if burn is not None:
                    outputs.write(f"burn_name={burn}\n")
            else:
                outputs.write("observed=false\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
