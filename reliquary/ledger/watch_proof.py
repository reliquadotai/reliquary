"""Whether the announcement watch is watching, as a payout pass reads it before it announces.

A payout of a payer with a delay stands on the chain as a hash for 7,200 blocks before anyone can
execute it. That delay protects only while somebody looks. The announcement watch
(``reliquary/ledger/watch.py``, ``.github/workflows/payout-watch.yml``) looks every hour, from
GitHub's runners. A run of it that read the chain's head and everything else it had to, and wrote
its report, ends with a step named ``Observed: collector <SS58> payer <SS58 or none> block <head>``
(``scripts/payout_watch_report.py``).

A pass announces nothing unless the newest such observation is less than ``MAX_AGE_SECONDS`` old,
names the pass's own collector and payer, and allows new announcements (``refusal``). The watch
does not gate withdrawals or miner executions. Burn execution needs an approval for the exact
hash, announcement block and amount (``burn_transfer_verdict``).

``Observed`` proves a complete reading, not that nothing was found. What the watch found is said
by a second step of the same job, written just after it (``verdict_name`` in the report's script):
``New announcements: allowed``, or ``New announcements: blocked (<classes>)`` when it found a proxy
it does not expect, an announcement it does not know or one listed twice, a batch that does not
reconcile, receipts that do not agree, or more open than its cap. A debt that is only overdue does
not block: the pass announces what settles it. The newest observation decides: one that blocks is
not made good by an older one that allowed. An observation with no such step (a watch older than
this rule), or one that does not read, allows nothing.

The observation is read on GitHub's public API, with no token (``read``):

- only runs of the workflow's own file on ``main`` that its schedule or a person started, in this
  repository. A pull request's run of that file runs other code, and its branch may be called
  ``main`` in a fork: it never counts;
- one list of runs per such event, as the heartbeat reads them
  (``scripts/payout_watch_heartbeat.py``): in one list, twenty runs of other events would fill the
  page before the filter here, and push an observation out of it. Every list must be read: with one
  missing, the newest observation is not known;
- only runs created inside the window. GitHub keeps a run's creation time and its commit through
  every attempt: a run created before the window and run again now runs the watch of the commit
  ``main`` had then, with today's variables, and never counts;
- the steps of each run's last attempt, so a run of the window that was run again counts for what
  it then observed;
- the observation's time is when its step ended;
- its age is counted on GitHub's own clock: the ``Date`` of its answers, each asked so that no
  cache answers without asking GitHub again. An answer with no ``Date`` that reads as a time, or
  one a cache held (``Age``), is no reading. A ``Date`` more than ``MAX_SKEW_SECONDS`` from the
  host's clock when its answer arrived announces nothing: one of the two clocks is wrong;
- the time passed since the reading is counted on a monotonic clock of the host that does not
  stop while the machine is suspended (``boot_clock``: ``CLOCK_BOOTTIME`` under Linux), from before
  the first request was sent (``monotonic_at``, ``elapsed_since``): added to the latest ``Date`` of
  the answers, it never puts GitHub's present too early;
- that time is also counted on the host's wall clock, from the same instant (``read_at``,
  ``wall_since``): the two clocks are read together, by the reading itself (``read_sync``), just
  before its first request, so that a reading that waited for its thread is anchored when it
  starts. The age is never counted on the wall clock, but the two must agree within
  ``CLOCK_TOLERANCE_SECONDS``: a clock that went back, or a difference past that tolerance (a
  clock that was set, a machine suspended or restored), announces nothing more in the pass. The
  next pass reads GitHub again;
- each time a pass is about to announce, the run's creation and the end of its step must both
  still be less than ``MAX_AGE_SECONDS`` old (``refusal``), less a margin: one second for the
  ``Date``, which is in whole seconds, and the tolerance between the two clocks. An observation
  read just inside the window does not hold for a pass that outlasts it.

What cannot be read is no observation: the pass then announces nothing.
"""

from __future__ import annotations

import asyncio
import email.utils
import json
import math
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone

REPOSITORY = "reliquadotai/reliquary"
WORKFLOW = "payout-watch.yml"
WORKFLOW_PATH = f".github/workflows/{WORKFLOW}"
BRANCH = "main"
# What starts the watch on main: its schedule, or a person with write access to this repository.
EVENTS = ("schedule", "workflow_dispatch")
# An observation older than this proves nothing about now. The watch runs every hour.
MAX_AGE_SECONDS = 3 * 3600
# How far after GitHub's clock an observation may be dated: both times are GitHub's, and agree to seconds.
MAX_AHEAD_SECONDS = 300
# How far GitHub's clock (the ``Date`` of its answers) and the host's may differ.
MAX_SKEW_SECONDS = 300
# The ``Date`` of an answer is in whole seconds: GitHub's clock may read up to a second later than it says.
DATE_MARGIN_SECONDS = 1.0
# How far the time passed since the reading may differ between the host's boot clock and its wall clock. The
# same is taken off the freshness with the margin of the ``Date``: an observation counts while it is less than
# ``MAX_AGE_SECONDS`` less both old.
CLOCK_TOLERANCE_SECONDS = 1.0
# The step's whole name, as scripts/payout_watch_report.py writes it (``observed_name``).
OBSERVED_NAME = re.compile(r"Observed: collector (?P<collector>\S+) payer (?P<payer>\S+) block (?P<block>\d+)")
# The step the report writes just after it (``verdict_name``): whether a pass may announce under this
# observation. Its whole name is ``New announcements: allowed`` or ``New announcements: blocked (<classes>)``,
# the classes taken from this closed set, sorted, separated by ", ".
VERDICT = "New announcements"
VERDICT_CLASSES = ("duplicate announcement", "open cap", "receipts", "reconciliation", "unexpected proxy",
                   "unknown announcement")
_CLASS = "(?:" + "|".join(VERDICT_CLASSES) + ")"
VERDICT_NAME = re.compile(rf"{VERDICT}: (?:(?P<allowed>allowed)|blocked \((?P<classes>{_CLASS}(?:, {_CLASS})*)\))")
ALLOWED, BLOCKED = "allowed", "blocked"
BURN_TRANSFER = "Burn transfer"
BURN_TRANSFER_NAME = re.compile(
    rf"{BURN_TRANSFER}: (?P<hash>0x[0-9a-f]{{64}}) block (?P<block>[1-9][0-9]{{0,11}}) "
    r"amount (?P<amount_rao>[1-9][0-9]{0,19}) (?P<verdict>approved|rejected)")
API = "https://api.github.com"
# Finished runs a list holds. The schedule's list then goes back twenty hours, for a window of three.
PER_PAGE = 20
HTTP_TIMEOUT_SECONDS = 20.0
USER_AGENT = "reliquary-ledger"


def runs_url(event: str) -> str:
    """The newest finished runs of the watch on ``main`` that ``event`` started."""
    return (f"{API}/repos/{REPOSITORY}/actions/workflows/{WORKFLOW}/runs"
            f"?branch={BRANCH}&event={event}&status=completed&per_page={PER_PAGE}")


RUNS_URLS = tuple(runs_url(event) for event in EVENTS)


def jobs_url(run_id: int) -> str:
    return f"{API}/repos/{REPOSITORY}/actions/runs/{int(run_id)}/jobs?filter=latest&per_page=100"


def _instant(text) -> float | None:
    """An ISO-8601 time as GitHub writes it (``2026-12-04T17:15:22Z``), in seconds; None: not one."""
    try:
        when = datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    except ValueError:
        return None
    return when.timestamp() if when.tzinfo is not None else None


def _utc(instant: float) -> str:
    return datetime.fromtimestamp(instant, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _dated(text) -> float | None:
    """An answer's ``Date`` header (``Fri, 04 Dec 2026 21:02:15 GMT``), in seconds; None: not one."""
    if not isinstance(text, str):
        return None
    try:
        when = email.utils.parsedate_to_datetime(text)
    except (TypeError, ValueError):
        return None
    return when.timestamp() if when.tzinfo is not None else None


def _held_by_a_cache(age) -> bool:
    """Whether an answer's ``Age`` header says a cache held it. None (no header) and 0: GitHub answered,
    or was asked again. What does not read as a count is taken as held."""
    if age is None:
        return False
    try:
        return int(str(age).strip()) != 0
    except ValueError:
        return True


def _seconds(value) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def counted(run: Mapping) -> bool:
    """Whether a finished run is the watch as it was reviewed: this repository's own ``main``, the
    workflow's own file, started by its schedule or by a person."""
    return (isinstance(run.get("id"), int) and not isinstance(run.get("id"), bool)
            and run.get("status") == "completed"
            and run.get("head_branch") == BRANCH
            and run.get("event") in EVENTS
            and run.get("path") == WORKFLOW_PATH
            and (run.get("repository") or {}).get("full_name") == REPOSITORY
            and (run.get("head_repository") or {}).get("full_name") == REPOSITORY)


def verdict(steps: Sequence[Mapping]) -> dict:
    """What a job's steps say of new announcements: ``{"new_announcements", "blocked_by",
    "verdict_steps"}``. ``verdict_steps``: the name and the conclusion of every step whose name
    begins as the verdict's. ``new_announcements`` is ``allowed`` only when there is such a step and
    each one succeeded and is named ``New announcements: allowed``; ``blocked`` (with the classes
    named, in ``blocked_by``) when each one reads and one blocks; None when there is none, or one
    does not read: a name that is not the whole of the verdict's (a step that was skipped keeps the
    bare ``New announcements``), or a step that did not succeed."""
    said = [(str(step.get("name") or ""), step.get("conclusion")) for step in steps or ()
            if str(step.get("name") or "").startswith(VERDICT)]
    read = [VERDICT_NAME.fullmatch(name) if conclusion == "success" else None for name, conclusion in said]
    blocked_by = sorted({name for named in read if named is not None and named["classes"]
                         for name in named["classes"].split(", ")})
    if not said or any(named is None for named in read):
        allowed = None
    else:
        allowed = BLOCKED if blocked_by else ALLOWED
    return {"new_announcements": allowed, "blocked_by": blocked_by if allowed == BLOCKED else [],
            "verdict_steps": [list(step) for step in said]}


def observation(run: Mapping, jobs: Sequence[Mapping]) -> dict | None:
    """What the last attempt of ``run`` observed, from its jobs' steps: when its ``Observed`` step
    ended (``at``), the collector and the payer watched (None: no payer), the finalized block, and
    what the same job says of new announcements (``verdict``). None: no step of that name
    succeeded, or it has no time."""
    found = None
    for job in jobs or ():
        for step in job.get("steps") or ():
            named = OBSERVED_NAME.fullmatch(str(step.get("name") or ""))
            at = _instant(step.get("completed_at"))
            if named is None or step.get("conclusion") != "success" or at is None:
                continue
            if found is None or at > found["at"]:
                payer = named["payer"]
                found = {"at": at, "at_utc": _utc(at), "collector": named["collector"],
                         "payer": None if payer == "none" else payer, "block": int(named["block"]),
                         "run_id": run["id"], "run_attempt": run.get("run_attempt"), "event": run.get("event"),
                         "run_created_at": run.get("created_at"), "head_sha": run.get("head_sha"),
                         "run_url": run.get("html_url"), **verdict(job.get("steps") or ())}
                burn = [s for s in job.get("steps") or () if str(s.get("name") or "").startswith(BURN_TRANSFER)]
                if len(burn) == 1 and burn[0].get("conclusion") == "success":
                    proof = BURN_TRANSFER_NAME.fullmatch(str(burn[0]["name"]))
                    if proof is not None:
                        found["burn"] = {"hash": proof["hash"], "block": int(proof["block"]),
                                         "amount_rao": int(proof["amount_rao"]), "verdict": proof["verdict"]}
    return found


def newest_observation(runs: Sequence[Mapping], jobs_of: Callable[[int], Sequence[Mapping]], *,
                       since: float) -> dict | None:
    """The newest observation among the runs that count and were created at ``since`` or later;
    None: none of them observed. A run created earlier is not read, whenever it ended: run again
    since, it kept its creation time and its commit, and what observed is the watch ``main`` had
    before the window. A run with no creation time, or none that reads as a time, is not read
    either."""
    ended = {run["id"]: _instant(run.get("updated_at")) for run in runs if counted(run)}
    created = {run["id"]: _instant(run.get("created_at")) for run in runs if counted(run)}
    recent = sorted((run for run in runs if counted(run) and ended[run["id"]] is not None
                     and created[run["id"]] is not None and created[run["id"]] >= since),
                    key=lambda run: ended[run["id"]], reverse=True)
    newest = None
    for run in recent:
        if newest is not None and ended[run["id"]] <= newest["at"]:
            break       # every step of this run, and of the older ones, ended before the one found
        seen = observation(run, jobs_of(run["id"]))
        if seen is not None and (newest is None or seen["at"] > newest["at"]):
            newest = seen
    return newest


def boot_clock() -> float:
    """Seconds on a monotonic clock of the host that goes on while the machine is suspended:
    ``CLOCK_BOOTTIME`` under Linux. Where there is none (macOS, Windows), ``time.monotonic``, which
    may stop during a suspension: the comparison with the wall clock (``refusal``) then stops the
    pass. The same clock anchors a reading and measures its age."""
    boottime = getattr(time, "CLOCK_BOOTTIME", None)
    return time.monotonic() if boottime is None else time.clock_gettime(boottime)


def elapsed_since(reading: Mapping | None, timer: Callable[[], float] = boot_clock) -> float | None:
    """Seconds passed on the host's boot clock (``timer``) since ``reading`` began; None: it does
    not say when that was (``monotonic_at``)."""
    began = None if reading is None else _seconds(reading.get("monotonic_at"))
    return None if began is None else float(timer()) - began


def wall_since(reading: Mapping | None, clock: Callable[[], float] = time.time) -> float | None:
    """Seconds passed on the host's wall clock (``clock``) since ``reading`` began; None: it does
    not say when that was (``read_at``). No age is counted on it: it is compared with
    ``elapsed_since``."""
    began = None if reading is None else _seconds(reading.get("read_at"))
    return None if began is None else float(clock()) - began


def _freshness_refusal(reading: Mapping | None, *, collector_coldkey: str, payer: str | None, elapsed: float | None,
                       wall_elapsed: float | None, earlier: float | None = None,
                       max_age: float = MAX_AGE_SECONDS) -> str | None:
    """Why ``reading`` (what ``read`` returned) is not usable, ``elapsed`` seconds
    after it began on the host's boot clock (``elapsed_since``) and ``wall_elapsed`` on its wall
    clock (``wall_since``); None: it may announce. The watch must have observed less than
    ``max_age`` ago, in a run created less than ``max_age`` ago, both less a margin
    (``DATE_MARGIN_SECONDS`` and ``CLOCK_TOLERANCE_SECONDS``), for this collector and this payer.
    Both ages are counted now, not when the reading was made: on
    GitHub's clock then (``github_at``) plus ``elapsed``, never on the host's wall clock.
    The wall clock only has to have agreed with GitHub's within ``MAX_SKEW_SECONDS`` when each
    answer arrived (``clock_skew_seconds``), and to have gone on as the boot clock did since:
    ``wall_elapsed`` within ``CLOCK_TOLERANCE_SECONDS`` of ``elapsed``. Neither time has a
    default, and one that is not a time from 0 on (None: the reading does not say when it was
    made) announces nothing. ``earlier``: ``elapsed`` when this pass last judged; a boot clock
    that reads less now went back, and announces nothing."""
    hours = f"{max_age / 3600:g} hours"
    if reading is None:
        return "the announcement watch's last observation was not read"
    if reading.get("error"):
        return f"the announcement watch's runs could not be read on GitHub: {reading['error']}"
    github_at, skew = _seconds(reading.get("github_at")), _seconds(reading.get("clock_skew_seconds"))
    if github_at is None:
        return ("the announcement watch's runs were read with no Date from GitHub: the age of its observation is "
                "not known")
    if skew is None:
        return (f"GitHub's clock ({_utc(github_at)}) was not compared with this host's: one of the two clocks "
                "may be wrong")
    if abs(skew) > MAX_SKEW_SECONDS:
        return (f"GitHub's clock ({_utc(github_at)}) was {abs(skew):.0f} s {'ahead of' if skew > 0 else 'behind'} "
                f"this host's when it answered, more than {MAX_SKEW_SECONDS} s: one of the two clocks is wrong")
    since = _seconds(elapsed)
    if since is None or not 0.0 <= since < math.inf:        # NaN fails too
        return ("the time passed since the announcement watch was read is not known on this host's monotonic "
                f"clock ({elapsed!r}): the age of its observation is not known")
    again = "Nothing more is announced in this pass; the next one reads GitHub again"
    if earlier is not None and since < float(earlier):
        return (f"this host's monotonic clock went back: {since:.1f} s after the announcement watch was read, "
                f"and {float(earlier):.1f} s when this pass last judged it. {again}")
    wall = _seconds(wall_elapsed)
    if wall is None or not 0.0 <= wall < math.inf:
        return ("the time passed since the announcement watch was read is not known on this host's wall clock "
                f"({wall_elapsed!r}; {since:.1f} s on its monotonic clock): the clock went back, or the reading "
                f"does not say when it was made. {again}")
    if abs(since - wall) > CLOCK_TOLERANCE_SECONDS:
        return (f"{since:.1f} s passed since the announcement watch was read on this host's monotonic clock and "
                f"{wall:.1f} s on its wall clock: they differ by more than {CLOCK_TOLERANCE_SECONDS:g} s (a clock "
                f"was set, or the machine was suspended or restored). {again}")
    now = github_at + since
    # The Date is in whole seconds and the two clocks may differ by their tolerance: both come off the window.
    margin = DATE_MARGIN_SECONDS + CLOCK_TOLERANCE_SECONDS
    fresh = f"not less than {hours} less a margin of {margin:g} s"
    seen = reading.get("observation")
    if not seen:
        return (f"no run of the announcement watch created on {BRANCH} in the last {hours} observed the chain "
                "completely and wrote its report")
    said = f"observed at {seen['at_utc']} (block {seen['block']}, run {seen['run_id']})"
    if seen["collector"] != collector_coldkey or seen["payer"] != payer or payer is None:
        return (f"the announcement watch last {said} collector {seen['collector']} and payer "
                f"{seen['payer'] or 'none'}, not this pass's collector {collector_coldkey} and payer "
                f"{payer or 'none'}")
    age = now - float(seen["at"])
    if age >= max_age - margin:
        return f"the announcement watch last {said}: {age / 3600:.2f} hours ago, {fresh}"
    # Its run was created inside the window when it was read. It must still be: a pass may outlast it.
    created = _instant(seen.get("run_created_at"))
    if created is None:
        return (f"the announcement watch last {said} in a run whose creation time does not read "
                f"({seen.get('run_created_at')!r})")
    if now - created >= max_age - margin:
        return (f"the announcement watch last {said} in a run created at {_utc(created)}: "
                f"{(now - created) / 3600:.2f} hours ago, {fresh}")
    if age < -MAX_AHEAD_SECONDS:
        return (f"the announcement watch last {said}, {-age:.0f} s after GitHub's own clock ({_utc(now)}): its "
                "answers do not agree")
    return None


def refusal(reading: Mapping | None, *, collector_coldkey: str, payer: str | None, elapsed: float | None,
            wall_elapsed: float | None, earlier: float | None = None, max_age: float = MAX_AGE_SECONDS) -> str | None:
    """Why a delayed payer cannot announce under its latest observation."""
    why = _freshness_refusal(reading, collector_coldkey=collector_coldkey, payer=payer, elapsed=elapsed,
                             wall_elapsed=wall_elapsed, earlier=earlier, max_age=max_age)
    if why is not None:
        return why
    seen = reading["observation"]
    said = f"observed at {seen['at_utc']} (block {seen['block']}, run {seen['run_id']})"
    allowed = seen.get("new_announcements")
    if allowed == BLOCKED and seen.get("blocked_by"):
        return (f"the announcement watch last {said} and blocks new announcements: "
                f"{', '.join(seen['blocked_by'])}. Read its report, and what it found, before anything is announced")
    if allowed != ALLOWED:
        steps = seen.get("verdict_steps") or []
        if not steps:
            return (f"the announcement watch last {said} and said nothing of new announcements: its run has no "
                    f"step named '{VERDICT}: ...' (a watch older than this rule allows nothing)")
        return (f"the announcement watch last {said} and what it says of new announcements does not read: "
                + "; ".join(f"step '{name}' ({conclusion})" for name, conclusion in steps))
    return None


def burn_transfer_verdict(reading: Mapping | None, *, collector_coldkey: str, payer: str | None,
                          elapsed: float | None, wall_elapsed: float | None, earlier: float | None,
                          call_hash: str, announced_block: int, amount_rao: int,
                          head: int) -> tuple[str | None, str]:
    why = _freshness_refusal(reading, collector_coldkey=collector_coldkey, payer=payer, elapsed=elapsed,
                             wall_elapsed=wall_elapsed, earlier=earlier)
    if why is not None:
        return None, why
    seen = reading["observation"]
    proof = seen.get("burn")
    if not isinstance(proof, Mapping) or not announced_block <= seen["block"] <= head or (
            proof.get("hash"), proof.get("block"), proof.get("amount_rao")
    ) != (call_hash, announced_block, amount_rao) or proof.get("verdict") not in ("approved", "rejected"):
        return None, "the watch's latest observation does not validate this burn transfer"
    verdict = proof["verdict"]
    return verdict, f"the watch {verdict} this burn transfer at block {seen['block']} (run {seen['run_id']})"


def http_json(url: str, *, timeout: float = HTTP_TIMEOUT_SECONDS) -> tuple[object, str | None, str | None]:
    """GET a JSON document of GitHub's public API, with no token, asking that no cache answers
    without asking GitHub again: (the document, the answer's ``Date`` header, its ``Age`` header)."""
    request = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json",
                                                   "X-GitHub-Api-Version": "2022-11-28",
                                                   "Cache-Control": "no-cache",
                                                   "User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - a constant https address
        return json.loads(response.read()), response.headers.get("Date"), response.headers.get("Age")


def read_sync(*, fetch: Callable[[str], object] | None = None, max_age: float = MAX_AGE_SECONDS,
              timer: Callable[[], float] = boot_clock, clock: Callable[[], float] = time.time) -> dict:
    """The watch's newest observation of the last ``max_age``, read on GitHub now:
    ``{"read_at", "monotonic_at", "github_at", "clock_skew_seconds", "source", "observation",
    "error"}``. ``read_at`` is the host's wall clock (``clock``) and ``monotonic_at`` its boot clock
    (``timer``), read here, one after the other, just before the first request is sent: the time
    passed since is counted from ``monotonic_at`` (``elapsed_since``) and compared with the wall
    clock's since ``read_at`` (``wall_since``). Neither is handed in: a caller's clock, read before
    this function got a thread to run in, would be older than the boot clock read here by that
    wait, and the two would not agree.
    ``github_at`` is GitHub's own clock: the latest ``Date`` of its answers. The window
    is counted back from the ``Date`` of the lists, not from ``read_at``. ``clock_skew_seconds`` is
    how far GitHub's clock was from the host's when an answer arrived: its ``Date`` less ``read_at``
    plus the time the reading had taken by then (``timer``), for the answer where that difference is
    largest in size. Every answer must carry a ``Date`` that reads as a
    time and must not have been held by a cache: one that does not is an error. It never raises:
    what could not be read is said in ``error``, and is no observation, whatever the lists that
    were read hold."""
    fetch = http_json if fetch is None else fetch
    # The two clocks, together, in the thread that sends the first request.
    now, began = float(clock()), float(timer())
    reading: dict = {"read_at": now, "monotonic_at": began, "github_at": None, "clock_skew_seconds": None,
                     "source": list(RUNS_URLS), "observation": None, "error": None}
    dates: list[float] = []
    skews: list[float] = []

    def asked(url: str):
        document, date, age = fetch(url)
        host = now + (timer() - began)              # the host's clock as this answer arrives
        at = _dated(date)
        if at is None:
            raise ValueError(f"GitHub's answer carries no Date that reads as a time ({date!r})")
        if _held_by_a_cache(age):
            raise ValueError(f"GitHub's answer was held by a cache (Age {age!r}): it is neither fresh nor "
                             "asked again")
        dates.append(at)
        skews.append(at - host)
        return document

    try:
        runs, listed = [], set()
        for event, url in zip(EVENTS, RUNS_URLS):
            answer = asked(url)
            page = answer.get("workflow_runs") if isinstance(answer, Mapping) else None
            if not isinstance(page, list):
                raise ValueError(f"the answer lists no runs for the event {event}")
            for run in page:
                if isinstance(run, Mapping) and run.get("id") not in listed:
                    listed.add(run.get("id"))
                    runs.append(run)

        def jobs_of(run_id: int) -> Sequence[Mapping]:
            answer = asked(jobs_url(run_id))
            jobs = answer.get("jobs") if isinstance(answer, Mapping) else None
            if not isinstance(jobs, list):
                raise ValueError(f"the answer lists no jobs for run {run_id}")
            return jobs

        seen = newest_observation(runs, jobs_of, since=max(dates) - max_age)
        if seen is not None and "burn" in seen:
            # A later incomplete run cannot cancel the ordinary payment verdict. It does hold a burn:
            # a later observation may have been unable to validate this one irreversible move.
            if any(counted(run) and run["id"] != seen["run_id"]
                   and (_instant(run.get("created_at")) or 0) >= max(dates) - max_age
                   and (_instant(run.get("updated_at")) or 0) > seen["at"] for run in runs):
                del seen["burn"]
        reading["github_at"], reading["clock_skew_seconds"] = max(dates), max(skews, key=abs)
        reading["observation"] = seen
    except urllib.error.HTTPError as exc:
        reading["error"] = f"HTTP {exc.code} {exc.reason}"
    except Exception as exc:  # noqa: BLE001 - whatever stops the reading is said, and nothing is announced
        reading["error"] = f"{type(exc).__name__}: {exc}"
    return reading


async def read(**kwargs) -> dict:
    """``read_sync``, off the event loop. It reads its own clocks once its thread runs: however long
    it waited for one, the two start together."""
    return await asyncio.to_thread(read_sync, **kwargs)


__all__ = [
    "ALLOWED",
    "BLOCKED",
    "BRANCH",
    "CLOCK_TOLERANCE_SECONDS",
    "DATE_MARGIN_SECONDS",
    "EVENTS",
    "MAX_AGE_SECONDS",
    "MAX_AHEAD_SECONDS",
    "MAX_SKEW_SECONDS",
    "OBSERVED_NAME",
    "PER_PAGE",
    "REPOSITORY",
    "RUNS_URLS",
    "VERDICT",
    "VERDICT_CLASSES",
    "VERDICT_NAME",
    "WORKFLOW",
    "WORKFLOW_PATH",
    "boot_clock",
    "counted",
    "elapsed_since",
    "jobs_url",
    "newest_observation",
    "observation",
    "read",
    "read_sync",
    "refusal",
    "runs_url",
    "verdict",
    "wall_since",
]
