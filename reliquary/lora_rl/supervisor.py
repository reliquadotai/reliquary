"""The managed loop supervisor (``reliquary rl lora-loops``): one loop process per managed LoRA RL order.

Each tick it lists the active managed orders (``GET /admin/v1/training/lora``), starts the loops missing (``spec.json``
in ``<state>/<task>/``, the loop key only in the child's environment), publishes each loop's metrics, reads the
exits, and writes each order's ``LoopStatus`` and the runner's status to the public bucket.

Exit 0 is done, exit 3 done with ``final_save_failed``; any other exit is restarted after a doubling delay (30 s to
600 s), once the order's gateway answers. While it does not, the loop waits (``waiting_gateway``) and nothing is
counted against it. Only a failed restart counts toward the give-up (3 within an hour): an attempt that ends in error
with the gateway up without having moved the run on (a row past the highest batch logged before it, or a new
checkpoint record; a resume re-logs the batches after its checkpoint). A pod loss followed by a resume never does. An
exit opens an outage, closed by the next attempt's first metrics row; the sampled tokens past the last checkpoint are
replayed. A restart of the supervisor kills its loops: a loop it finds published ``running`` is credited the same way,
its outage open from that status's last write.
A live loop's gateway is probed too: the SDK retries a lost pod's requests for up to 2 h, so a loop whose gateway does
not answer for ``GATEWAY_LOST_S`` gets SIGTERM (SIGKILL 60 s later); its outage opens at the first failed probe, and its
exit is never counted, whatever the gateway answers by then.
An order no longer listed gets SIGTERM, then SIGKILL after 60 s. An order whose stop is requested
(``loop_stop_requested_at``) is never started or restarted: it ends ``done`` (``stopped_before_start``); a live loop
reads the stop itself between steps.
The env registry is mandatory: while the served catalog (``RELIQUARY_ENV_CATALOG_FILE``, kept by ``reliquary registry
sync``) is unreadable no loop starts and the runner status says ``registry_unavailable``; an order naming a catalog env
it does not serve is not started (its status reason ``environment_not_in_registry``) until a sync serves it."""
from __future__ import annotations

import asyncio
import json
import logging
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from reliquary.environment import native_versions
from reliquary.lora_rl.keys import MIN_SECRET_BYTES, SECRET_ENV, loop_key, secret_fingerprint
from reliquary.lora_rl.loop import EXIT_SAVE_FAILED, SESSIONS_FILE, LoopSpec, write_spec_file
from reliquary.lora_rl.metrics import MetricsPublisher, metric_env, metric_step
from reliquary.shared.training_outputs import finite
from reliquary.lora_rl.status import (
    LoopStatus, read_loop_status, write_loop_status, write_runner_status,
)

logger = logging.getLogger(__name__)

TICK_S = 15.0
KILL_AFTER_S = 60.0
BACKOFF_START_S = 30.0
BACKOFF_MAX_S = 600.0
LIST_PATH = "/admin/v1/training/lora"
SAMPLED_KEY = "tokens/cumulative/sampled"
GATEWAY_TIMEOUT_S = 5.0
# A live loop's gateway down this long (about two ticks after the first failed probe): the pod is lost.
GATEWAY_LOST_S = 30.0
TERMINAL = ("done", "gave_up")
NOT_IN_REGISTRY = "environment_not_in_registry"
# Sandbox sessions all agentic loops of the host hold at once (the orchestrator's own default cap).
LOOP_SESSIONS_MAX_ENV, LOOP_SESSIONS_MAX = "RELIQUARY_LOOP_SESSIONS_MAX", 96


@dataclass
class _Loop:
    spec: LoopSpec
    status: LoopStatus
    proc: Any = None
    attempt_rows: int = 0               # metrics rows when the attempt started
    attempt_batch: int = -1             # the highest batch logged when the attempt started
    attempt_started: float = 0.0
    attempt_checkpoints: int = 0        # resumable checkpoint records when the attempt started
    resumed: bool = False               # the attempt wrote a row of its own (it may re-do logged batches)
    progressed: bool = False            # ... past the highest batch logged before it, or a new checkpoint
    restart_at: float = 0.0
    backoff: float = BACKOFF_START_S
    outage_start: float | None = None
    checkpoints: int = 0
    kill_at: float | None = None        # set: stopping (the order is no longer listed)
    lost_since: float | None = None     # the live loop's first failed gateway probe
    lost_kill_at: float | None = None   # set: terminated for a lost gateway, killed at this time
    stop_requested: bool = False        # the order's stop is requested: never (re)started
    tags: list[str] = field(default_factory=list)


class LoraLoopSupervisor:
    """``admin``: ``json(method, path)`` (``eval.operator.AdminClient``). ``spawn(spec_path, key)``: a process
    handle (``poll``/``terminate``/``kill``). ``put``/``get``: the public bucket's. ``gateway_ok(base_url)``: whether
    the order's gateway answers. ``secret``: ``RELIQUARY_LORA_LOOP_KEY_SECRET`` (None or shorter than 32 bytes: no
    loop starts, and the runner status says so)."""

    def __init__(self, admin, spawn: Callable[[Path, str], Any], *, state_dir: Path, secret: bytes | None,
                 admin_url: str, admin_secret: str, put, get, gateway_ok: Callable[[str], bool],
                 grader_socket: Path, clock: Callable[[], float] = time.time, limit: int = 4,
                 give_up_after: int = 3, give_up_window_s: float = 3600.0, sandbox: bool = False,
                 sandbox_reason: str | None = None,
                 sessions_max: int = LOOP_SESSIONS_MAX,
                 registry: Callable[[], Mapping[str, Any]] | None = None) -> None:
        self._admin, self._spawn = admin, spawn
        self._state_dir = Path(state_dir)
        self._secret = secret
        self._admin_url, self._admin_secret = admin_url, admin_secret
        self._put, self._get = put, get
        self._gateway_ok = gateway_ok
        self._grader_socket = Path(grader_socket)
        self._sandbox = bool(sandbox)           # the loops can play agentic episodes (``sandbox_ready``)
        self._sandbox_reason = None if self._sandbox else sandbox_reason
        self._sessions_max = int(sessions_max)
        self._shares: dict[str, int] = {}
        self._clock = clock
        self._limit, self._give_up_after, self._give_up_window_s = limit, give_up_after, give_up_window_s
        self._loops: dict[str, _Loop] = {}
        # The served registry catalog (``native_versions.served_document``), read each tick before any start.
        self._registry = registry or (lambda: native_versions.served_document())
        self._registry_down: str | None = None
        if secret is None:
            self._unavailable: str | None = "loop_key_secret_unset"
        elif len(secret) < MIN_SECRET_BYTES:
            self._unavailable = "loop_key_secret_too_short"
        else:
            self._unavailable = None
        if self._unavailable is not None:
            logger.error("lora loops: %s (%s): no managed loop starts", self._unavailable, SECRET_ENV)

    def tick(self) -> None:
        now = self._clock()
        try:
            rows = self._admin.json("GET", LIST_PATH)["orders"]
        except Exception as exc:  # noqa: BLE001 - the admin down: keep what runs
            logger.warning("lora loops: the managed orders are unreadable (%r); keeping what runs", exc)
            rows = None
        asyncio.run(self._tick(now, rows))

    async def _tick(self, now: float, rows: list[Mapping[str, Any]] | None) -> None:
        gateways: dict[str, bool] = {}

        def gateway_ok(url: str) -> bool:
            if url not in gateways:
                try:
                    gateways[url] = bool(self._gateway_ok(url))
                except Exception:  # noqa: BLE001 - unknown is down
                    gateways[url] = False
            return gateways[url]

        steps = [lambda: self._start_missing(now, gateway_ok), lambda: self._observe(now),
                 lambda: self._handle_exits(now, gateway_ok), lambda: self._reap_stopping(now),
                 lambda: self._share_sessions(), lambda: self._write_statuses(now)]
        if rows is not None:
            steps.insert(0, lambda: self._sync_orders(rows, now))
        for step in steps:
            try:
                await step()
            except Exception:  # one failed step must not take the loops down with it
                logger.exception("lora loops: a tick step failed; continuing")

    # -- orders --------------------------------------------------------------------------------------------------

    async def _sync_orders(self, rows: list[Mapping[str, Any]], now: float) -> None:
        listed: dict[str, LoopSpec] = {}
        stops: set[str] = set()
        for row in rows:
            try:
                listed[str(row["task_id"])] = LoopSpec.from_admin(row, log_root=self._state_dir)
            except (KeyError, TypeError, ValueError) as exc:
                logger.error("lora loops: unusable order row %r (%r)", row.get("task_id"), exc)
                continue
            if row.get("loop_stop_requested_at") is not None:
                stops.add(str(row["task_id"]))
        for task_id, loop in self._loops.items():
            if task_id not in listed and loop.kill_at is None:
                if loop.proc is not None:
                    logger.info("lora loops: %s is no longer listed: stopping its loop", task_id)
                    loop.proc.terminate()
                loop.kill_at = now + KILL_AFTER_S
                loop.status.state = "stopping"
        for task_id, spec in listed.items():
            loop = self._loops.get(task_id)
            if loop is None or loop.kill_at is not None and loop.proc is None:
                loop = self._loops[task_id] = await self._load(spec)
            else:
                loop.spec = spec
            loop.stop_requested = task_id in stops

    async def _load(self, spec: LoopSpec) -> _Loop:
        """A loop for ``spec``, carrying on from its published status (a restarted supervisor)."""
        status = LoopStatus(task_id=spec.task_id, state="starting", step=0, last_checkpoint_at=None, restarts=[],
                            failures=[], outages=[], replayed_tokens=0, reason=None, written_at=0.0)
        loop = _Loop(spec=spec, status=status, tags=[metric_env(name) for name, _, _ in spec.environments])
        loop.checkpoints = len(_checkpoint_records(spec.log_path))
        try:
            previous = await read_loop_status(self._get, spec.task_id)
        except Exception as exc:  # noqa: BLE001 - a fresh record rather than no loop
            logger.warning("lora loops: the status of %s is unreadable (%r)", spec.task_id, exc)
            previous = None
        if previous is None:
            return loop
        status.step, status.last_checkpoint_at = previous.step, previous.last_checkpoint_at
        status.restarts, status.failures = list(previous.restarts), list(previous.failures)
        status.outages, status.replayed_tokens = list(previous.outages), previous.replayed_tokens
        if previous.state in TERMINAL:
            status.state, status.reason = previous.state, previous.reason
        elif previous.state == "running":
            # its loop died with the previous supervisor: an exit at its last write
            status.restarts.append(previous.written_at)
            status.replayed_tokens += _replayed(spec.log_path)
            loop.outage_start = previous.written_at
        elif (previous.state in ("starting", "waiting_gateway") and status.outages
              and status.outages[-1][1] == previous.written_at):
            loop.outage_start = status.outages.pop()[0]       # published open, up to its last write
        return loop

    # -- processes -----------------------------------------------------------------------------------------------

    async def _share_sessions(self) -> None:
        """Each running agentic loop's share of the host's sessions (``split_sessions``), in its
        ``<state>/<task>/sessions.json`` (the loop re-reads it)."""
        needs = {task_id: loop.spec.max_live_sessions() for task_id, loop in self._loops.items()
                 if loop.proc is not None and loop.spec.episodes}
        shares = split_sessions(self._sessions_max, needs)
        for task_id, cap in shares.items():
            if self._shares.get(task_id) == cap:
                continue
            path = self._state_dir / task_id / SESSIONS_FILE
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(json.dumps({"cap": cap}))
            tmp.replace(path)
        self._shares = shares

    def _alive(self) -> int:
        return sum(1 for loop in self._loops.values() if loop.proc is not None)

    def _served_registry(self) -> Mapping[str, Any] | None:
        """The served registry catalog, None (logged once) while it is unreadable: no loop starts."""
        try:
            document = self._registry()
        except native_versions.RegistryUnavailable as exc:
            if self._registry_down is None:
                logger.error("lora loops: %s: no managed loop starts", exc)
            self._registry_down = native_versions.RegistryUnavailable.code
            return None
        if self._registry_down is not None:
            logger.info("lora loops: the env registry is readable again")
        self._registry_down = None
        return document

    async def _start_missing(self, now: float, gateway_ok: Callable[[str], bool]) -> None:
        if self._unavailable is not None:
            return
        registry = self._served_registry()
        for task_id, loop in sorted(self._loops.items()):
            if loop.proc is not None or loop.kill_at is not None or loop.status.state in TERMINAL:
                continue
            if loop.stop_requested:
                # Stopped before (re)starting: nothing runs, nothing to save; the platform may retire it.
                logger.info("lora loops: %s is stopped before its loop starts", task_id)
                loop.status.state, loop.status.reason = "done", "stopped_before_start"
                if loop.outage_start is not None:            # a restart's outage ends with the stop
                    loop.status.outages.append((loop.outage_start, now))
                    loop.outage_start = None
                continue
            if now < loop.restart_at or registry is None:
                continue
            missing = registry_missing(loop.spec, registry)
            if missing:
                if loop.status.reason != NOT_IN_REGISTRY:
                    logger.error("lora loops: not starting %s: the env registry serves no version of %s", task_id,
                                 ", ".join(missing))
                loop.status.state, loop.status.reason = "starting", NOT_IN_REGISTRY
                continue
            if loop.status.reason == NOT_IN_REGISTRY:
                loop.status.reason = None
            if not gateway_ok(loop.spec.base_url):
                loop.status.state = "waiting_gateway"
                continue
            if self._alive() >= self._limit:
                loop.status.state = "starting"
                continue
            # Snapshot before spawn. The child can truncate the previous attempt's log on resume.
            rows = _metric_rows(loop.spec.log_path)
            loop.attempt_rows, loop.attempt_batch = len(rows), _max_batch(rows)
            loop.attempt_started = now
            loop.attempt_checkpoints = len(_checkpoint_records(loop.spec.log_path))
            spec_path = self._state_dir / task_id / "spec.json"
            write_spec_file(spec_path, loop.spec, admin_url=self._admin_url,
                            admin_secret=self._admin_secret.encode())
            try:
                loop.proc = self._spawn(spec_path, loop_key(self._secret, task_id))
            except OSError as exc:
                logger.error("lora loops: cannot start %s (%r)", task_id, exc)
                loop.restart_at = now + loop.backoff
                continue
            logger.info("lora loops: started the loop of %s", task_id)
            loop.resumed = loop.progressed = False
            loop.status.state = "starting"

    async def _observe(self, now: float) -> None:
        """Each loop's progress from its log: the attempt's first new row ends the outage; metrics published."""
        for task_id, loop in self._loops.items():
            rows = _metric_rows(loop.spec.log_path)
            if rows:
                loop.status.step = int(rows[-1]["progress/batch"])
            records = _checkpoint_records(loop.spec.log_path)
            checkpoints = len(records)
            if checkpoints > loop.checkpoints:
                loop.checkpoints, loop.status.last_checkpoint_at = checkpoints, now
            if loop.proc is not None and not loop.resumed and (
                len(rows) > loop.attempt_rows or _has_fresh_start(rows, loop.attempt_started)
            ):
                loop.resumed = True
                if loop.kill_at is None:
                    loop.status.state = "running"
                if loop.outage_start is not None:
                    loop.status.outages.append((loop.outage_start, now))
                    loop.outage_start = None
            if (loop.proc is not None and not loop.progressed
                    and (_max_batch(rows[loop.attempt_rows:]) > loop.attempt_batch
                         or checkpoints > loop.attempt_checkpoints)):
                loop.progressed, loop.backoff = True, BACKOFF_START_S
            try:
                await MetricsPublisher(task_id, self._put, self._get, clock=self._clock).publish(
                    Path(loop.spec.log_path) / "metrics.jsonl", loop.tags, rows=rows, records=records)
            except Exception as exc:  # noqa: BLE001 - the next tick publishes them
                logger.warning("lora loops: the metrics of %s were not published (%r)", task_id, exc)

    async def _handle_exits(self, now: float, gateway_ok: Callable[[str], bool]) -> None:
        for task_id, loop in self._loops.items():
            if loop.proc is None or loop.kill_at is not None:
                continue
            code = loop.proc.poll()
            if code is None:
                self._probe_live(task_id, loop, now, gateway_ok)
                continue
            loop.proc = None
            lost = loop.lost_kill_at is not None
            loop.lost_since = loop.lost_kill_at = None
            status = loop.status
            _note_exit(loop.spec.log_path, now, code, "gateway_lost" if lost else "exit", row_step_last(loop))
            if code == 0:
                logger.info("lora loops: the loop of %s is done", task_id)
                status.state, status.reason = "done", None
                continue
            if code == EXIT_SAVE_FAILED:
                logger.error("lora loops: the loop of %s stopped but its final save failed", task_id)
                status.state, status.reason = "done", "final_save_failed"
                continue
            status.restarts.append(now)
            if loop.outage_start is None:
                loop.outage_start = now
            if loop.resumed:                         # rows already credited are not replayed twice
                status.replayed_tokens += _replayed(loop.spec.log_path)
            failed = not loop.progressed and not lost and gateway_ok(loop.spec.base_url)
            if failed:
                status.failures.append(now)
            recent = [t for t in status.failures if now - t < self._give_up_window_s]
            if len(recent) >= self._give_up_after:
                logger.error("lora loops: %s failed %d restarts within %.0f s: giving up", task_id, len(recent),
                             self._give_up_window_s)
                status.state, status.reason = "gave_up", "restarts"
                continue
            logger.warning("lora loops: the loop of %s exited (%s, %s); restart in %.0f s", task_id, code,
                           "failed" if failed else "not counted", loop.backoff)
            loop.restart_at = now + loop.backoff
            loop.backoff = min(loop.backoff * 2, BACKOFF_MAX_S)
            status.state = "starting"

    def _probe_live(self, task_id: str, loop: _Loop, now: float, gateway_ok: Callable[[str], bool]) -> None:
        """A live loop whose gateway stays down ``GATEWAY_LOST_S``: terminated, its outage open since the loss."""
        if loop.lost_kill_at is not None:
            if now >= loop.lost_kill_at:
                logger.warning("lora loops: the loop of %s did not stop after its gateway was lost: killing it",
                               task_id)
                loop.proc.kill()
            return
        if gateway_ok(loop.spec.base_url):
            loop.lost_since = None
            return
        if loop.lost_since is None:
            loop.lost_since = now
        if now - loop.lost_since < GATEWAY_LOST_S:
            return
        logger.warning("lora loops: the gateway of %s has not answered since %.0f: stopping its loop", task_id,
                       loop.lost_since)
        loop.proc.terminate()
        loop.lost_kill_at = now + KILL_AFTER_S
        if loop.outage_start is None:
            loop.outage_start = loop.lost_since
        loop.status.state = "waiting_gateway"

    async def _reap_stopping(self, now: float) -> None:
        for task_id, loop in list(self._loops.items()):
            if loop.kill_at is None:
                continue
            if loop.proc is None or loop.proc.poll() is not None:
                del self._loops[task_id]
            elif now >= loop.kill_at:
                logger.warning("lora loops: the loop of %s did not stop: killing it", task_id)
                loop.proc.kill()

    # -- status --------------------------------------------------------------------------------------------------

    async def _write_statuses(self, now: float) -> None:
        for task_id, loop in self._loops.items():
            status = loop.status
            status.written_at = now
            published = LoopStatus(**{**status.__dict__, "outages": status.outages + (
                [(loop.outage_start, now)] if loop.outage_start is not None else [])})
            try:
                await write_loop_status(self._put, published)
            except Exception as exc:  # noqa: BLE001
                logger.warning("lora loops: the status of %s was not written (%r)", task_id, exc)
        await write_runner_status(self._put, grader_socket=self._grader_socket.exists(), sandbox=self._sandbox,
                                  sandbox_reason=self._sandbox_reason,
                                  running=self._alive(),
                                  limit=self._limit, written_at=now,
                                  reason=self._unavailable or self._registry_down,
                                  key_fingerprint=None if self._unavailable else secret_fingerprint(self._secret))


def registry_missing(spec: LoopSpec, registry: Mapping[str, Any]) -> list[str]:
    """The catalog envs of ``spec`` the served registry has no version of (customer versions are the hub's)."""
    from reliquary.customer_env import is_customer_env

    return [name for name, _, _ in spec.environments
            if not is_customer_env(name) and native_versions.registry_entry(name, registry) is None]


def _jsonl(path: Path) -> list[dict]:
    try:
        text = Path(path).read_text()
    except OSError:
        return []
    out = []
    for line in text.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            out.append(row)
    return out


EXITS_FILE = "exits.jsonl"


def _note_exit(log_path: str, now: float, code: int, cause: str, step: int | None) -> None:
    """One line per loop exit in the order's log dir: when, the exit code, why (``gateway_lost``: stopped by the
    supervisor after its gateway stopped answering; ``exit``: the loop ended itself), the last logged step."""
    try:
        with open(Path(log_path) / EXITS_FILE, "a") as f:
            f.write(json.dumps({"at": now, "code": code, "cause": cause, "step": step}) + "\n")
    except OSError:
        logger.warning("lora loops: the exit of %s was not noted", log_path)


def row_step_last(loop) -> int | None:
    rows = _metric_rows(loop.spec.log_path)
    return int(rows[-1]["progress/batch"]) if rows else None


def _metric_rows(log_path: str) -> list[dict]:
    return [{**r, "progress/batch": step} for r in _jsonl(Path(log_path) / "metrics.jsonl")
            if (step := metric_step(r)) is not None]


def _has_fresh_start(rows: list[dict], started: float) -> bool:
    # A resumed log can be shorter than its predecessor until the replay catches up.
    return any(r.get("reliquary/attempt_start") == 1 and finite(r.get("reliquary/observed_at"))
               and r["reliquary/observed_at"] >= started for r in reversed(rows))


def _max_batch(rows: list[dict]) -> int:
    return max((int(r["progress/batch"]) for r in rows), default=-1)


def _checkpoint_records(log_path: str) -> list[dict]:
    """The resumable records (the cookbook's ``get_last_checkpoint``: those with a ``state_path``)."""
    return [r for r in _jsonl(Path(log_path) / "checkpoints.jsonl") if r.get("state_path")]


def _replayed(log_path: str) -> int:
    """Sampled tokens past the checkpoint a restart resumes from: sampled again."""
    sampled = [r[SAMPLED_KEY] for r in _metric_rows(log_path) if SAMPLED_KEY in r]
    if not sampled:
        return 0
    records = _checkpoint_records(log_path)
    resumed = int(((records[-1].get("cumulative_tokens") or {}).get("sampled", 0))) if records else 0
    return max(0, int(sampled[-1]) - resumed)


CHILD_DROPPED_ENV = (SECRET_ENV, "RELIQUARY_ADMIN_SECRET")


def subprocess_spawn(state_dir: Path, env: Mapping[str, str]) -> Callable[[Path, str], Any]:
    """Start ``python -m reliquary.lora_rl.loop --spec <spec>`` with the loop key in ``TINKER_API_KEY`` (never on
    disk) and without the host's secrets; its output appends to ``<state_dir>/<task>.log``."""
    child = {k: v for k, v in env.items() if k not in CHILD_DROPPED_ENV}

    def spawn(spec_path: Path, key: str) -> Any:
        spec_path = Path(spec_path)
        log = open(Path(state_dir) / f"{spec_path.parent.name}.log", "ab")
        try:
            return subprocess.Popen([sys.executable, "-m", "reliquary.lora_rl.loop", "--spec", str(spec_path)],
                                    env={**child, "TINKER_API_KEY": key}, stdout=log, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL)
        finally:
            log.close()

    return spawn


def split_sessions(total: int, needs: Mapping[str, int]) -> dict[str, int]:
    """``total`` sessions split across loops: the smallest needs met first, the rest shared evenly (at least 1)."""
    shares, left = {}, int(total)
    pending = sorted(needs.items(), key=lambda item: (item[1], item[0]))
    while pending:
        even = max(1, left // len(pending))
        task_id, need = pending.pop(0)
        shares[task_id] = min(int(need), even)
        left = max(0, left - shares[task_id])
    return shares


# The env hub's task resolvers (reliquary-envhub ``episode_source``, ``admin``): a version's tasks resolve only where
# the sandbox client ships them.
SANDBOX_RESOLVERS = ("reliquary_sandbox_verifiers.customer", "reliquary_sandbox_verifiers.customer_harbor",
                     "reliquary_sandbox_verifiers.customer_openenv", "reliquary_sandbox.customer_versions")


def sandbox_refusal(environ: Mapping[str, str]) -> str | None:
    """Why a loop started here cannot play agentic episodes, or None: the orchestrator's sandbox key must be set (the
    child inherits it), and the sandbox client, the harness, the env hub and the hub's task resolvers installed."""
    import importlib
    import importlib.util

    from reliquary.customer_env import hub

    if not (environ.get("RELIQUARY_SANDBOX_VALIDATOR_KEY_FILE") or environ.get("RELIQUARY_SANDBOX_VALIDATOR_KEY_ID")):
        return "RELIQUARY_SANDBOX_VALIDATOR_KEY_FILE is not set"
    from reliquary.sandbox.orchestrator import key_problem

    problem = key_problem(environ)
    if problem is not None:
        return f"sandbox key unusable: {problem}"[:400]
    for name in ("reliquary_sandbox", "reliquary_harness"):
        if importlib.util.find_spec(name) is None:
            return f"{name} is not installed"
    if hub.hub() is None:
        return "reliquary-envhub is not installed"
    for name in SANDBOX_RESOLVERS:
        try:
            importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001 - missing or broken: either way tasks do not resolve
            return f"{name} is not importable ({type(exc).__name__}: {exc})"[:300]
    return None


def sandbox_ready(environ: Mapping[str, str]) -> bool:
    """Whether a loop started here can play agentic episodes (``sandbox_refusal`` is None)."""
    return sandbox_refusal(environ) is None


def http_gateway_ok(base_url: str) -> bool:
    """Whether the order's gateway answers its health route (``/api/v1/healthz``)."""
    try:
        return httpx.get(base_url.rstrip("/") + "/api/v1/healthz", timeout=GATEWAY_TIMEOUT_S).status_code == 200
    except (httpx.HTTPError, OSError):
        return False


__all__ = ["BACKOFF_MAX_S", "BACKOFF_START_S", "GATEWAY_LOST_S", "KILL_AFTER_S", "LoraLoopSupervisor", "TICK_S", "http_gateway_ok",
           "registry_missing", "SANDBOX_RESOLVERS", "sandbox_ready", "sandbox_refusal", "split_sessions",
           "subprocess_spawn"]
