"""The controller supervisor: one async RL controller process per training task, and the map file the RL front
reads (``{"default": task | null, "tasks": {task: {"port", "run", "model"?}}}``). ``model`` (``{"id", "revision"}``,
from the task's generation contract) lets miners keep to tasks their engine can play.

A retired task keeps its controller until its bill is final (its last period settled), whether its base is still
listed or not; then it is stopped (SIGTERM, SIGKILL after ``KILL_AFTER_S``). A controller that dies is restarted
with a doubling delay. ``final_path`` keeps the bills seen final across supervisor restarts: a check can list hundreds
of thousands of objects, and a restart made them all again before it reached the bills still open.

The default task (bare paths) is ``RELIQUARY_RL_DEFAULT_TASK`` when kept, else the one already chosen while it is
kept (running or restarting: the front answers 503 meanwhile), else the first task seen (``order_path`` keeps that
order across supervisor restarts), an active one before one that is only closing.

``registry_watch`` (``customer_env.registry_watch``): checks the registry snapshot against the code each tick it is
due; serving from it, no controller starts before its catalog is written, and all restart when it changes."""
from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import tempfile
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from reliquary.rl_orders.runtime import requires_owned_training_runtime

logger = logging.getLogger(__name__)

TICK_S = 15.0
KILL_AFTER_S = 90.0              # past what a market takes to end its requests, its episodes and its state
BACKOFF_START_S = 30.0
BACKOFF_MAX_S = 600.0
OPEN_BILL_ALERT_AFTER_S = 24 * 3600.0       # a bill turns final about 80 min after its task retires
OPEN_BILL_ALERT_EVERY_S = 3600.0
SWEEP_EVERY_S = 3600.0
# Checking that an old retired order is final lists its whole job; past this, the rest waits for the next tick.
FINAL_CHECKS_S = 20.0
# A retired market order's address stays routed this long: past the longest lease (65 536 tokens at
# ``tinker_market.jobs.LEASE_TOKENS_PER_S``), so a miner still delivers the jobs it leased through it.
RETIRED_ROUTE_S = 3 * 3600.0
DEFAULT_TASK_ENV = "RELIQUARY_RL_DEFAULT_TASK"
TRAINING_PARAM = "training_order"


class _Running:
    def __init__(self, proc: Any, port: int, started: float) -> None:
        self.proc, self.port, self.started = proc, port, started


class Supervisor:
    """``registry_reader()``: the registry's entries by task id. ``spawn(task_id, port, entry)``: a process handle
    (``poll``/``terminate``/``kill``). ``final_of(entry)``: whether a retired task's bill is final.
    ``retired_time(entry)``: when it retired, in seconds (a bill not final a day later is logged hourly; None: off).
    ``deliveries``: copies a finished order's final model for its customer (``rl_orders.pod_delivery``), and
    its ``sweep`` drops expired Tinker deliveries; None: off."""

    def __init__(self, registry_reader: Callable[[], Mapping[str, Any]], spawn: Callable[[str, int, Any], Any], *,
                 ports: range, map_path: Path, clock: Callable[[], float] = time.time,
                 final_of: Callable[[Any], bool], default_task: str | None = None,
                 order_path: Path | None = None, final_path: Path | None = None,
                 retired_time: Callable[[Any], float] | None = None,
                 deliveries: Any = None, registry_watch: Any = None,
                 base_market_of: Callable[[Any], str | None] = lambda entry: None,
                 standing_bases: tuple[str, ...] = ()) -> None:
        self._registry_watch = registry_watch
        # Base markets that run with or without an order (an adapter's load test needs its base's market).
        self._standing = tuple(standing_bases)
        # A task served by its base's market process (``base:<model>@<rev>``, LoRA market phase 1): the process
        # runs under that key in ``_running``, and each of its tasks maps to its port.
        self._base_market_of = base_market_of
        self._aliases: dict[str, str] = {}
        self._retired_routes: dict[str, tuple[str, float]] = {}     # task -> its base market, routed until
        self._registry_reader = registry_reader
        self._spawn = spawn
        self._ports = ports
        self._map_path = Path(map_path)
        self._clock = clock
        self._final_of = final_of
        self._default_task = default_task or None
        self._running: dict[str, _Running] = {}
        self._stopping: dict[str, tuple[_Running, float]] = {}     # the process, when to kill it
        self._backoff: dict[str, float] = {}
        self._restart_at: dict[str, float] = {}
        self._written: str | None = None
        self._models: dict[str, dict] = {}
        self._finished: set[str] = set()                           # stopped for good (final)
        self._unchecked: set[str] = set()                          # retired, finality not looked at yet
        self._routed_before = self._load_routed()                  # what the last supervisor's map routed
        self._unserved: set[str] = set()                           # on no base market (logged once)
        self._chosen: str | None = None                            # the current default
        self._order_path = None if order_path is None else Path(order_path)
        self._order: list[str] = self._load_order()
        self._final_path = None if final_path is None else Path(final_path)
        self._final: dict[str, int] = self._load_final()           # task -> the round it retired at (``_for_good``)
        self._final_written = dict(self._final)
        self._retired_time = retired_time
        self._deliveries = deliveries
        self._open_bills: set[str] = set()                         # retired, not final when last looked at
        self._alerted_at: dict[str, float] = {}
        self._swept_at: float | None = None

    def _load_routed(self) -> set[str]:
        try:
            return set(json.loads(self._map_path.read_text())["tasks"])
        except (OSError, ValueError, KeyError, TypeError):
            return set()

    def backoff_of(self, task_id: str) -> float:
        return self._backoff.get(task_id, BACKOFF_START_S)

    def _free_port(self) -> int | None:
        used = {r.port for r in self._running.values()} | {r.port for r, _ in self._stopping.values()}
        return next((p for p in self._ports if p not in used), None)

    def tick(self) -> None:
        now = self._clock()
        try:
            entries = self._registry_reader()
        except Exception as exc:
            logger.warning("rl supervisor: registry unreadable (%r); keeping what runs", exc)
            entries = None
        steps = [lambda: self._reap_stopping(now), lambda: self._revive_dead(now)]
        if self._registry_watch is not None:
            steps.insert(0, lambda: self._watch_registry(now))
        if entries is not None:
            steps = [*steps[:-1], lambda: self._stop_finished(entries, now), steps[-1],
                     lambda: self._start_missing(entries, now), lambda: self._read_models(entries),
                     lambda: self._note_order(entries), lambda: self._alert_open_bills(entries, now),
                     lambda: self._deliver_finished(entries), lambda: self._sweep_expired(entries, now)]
        for step in [*steps, lambda: self._choose_default(entries), self._write_map, self._write_final]:
            try:
                step()
            except Exception:                  # one failed step must not take the controllers down with us
                logger.exception("rl supervisor: a tick step failed; continuing")

    def _watch_registry(self, now: float) -> None:
        if not self._registry_watch.tick():
            return
        for task_id, run in list(self._running.items()):
            logger.info("rl supervisor: restarting %s on the new registry snapshot", task_id)
            run.proc.terminate()
            del self._running[task_id]
            self._stopping[task_id] = (run, now + KILL_AFTER_S)

    def shutdown(self, *, sleep: Callable[[float], None] = time.sleep) -> None:
        """Every process told to stop, and waited for up to ``KILL_AFTER_S``: a market ends its episodes on their
        gateway and writes its state. Killed with the container, it did neither (2026-12-29)."""
        until = self._clock() + KILL_AFTER_S
        for task_id, run in self._running.items():
            logger.info("rl supervisor: stopping %s", task_id)
            run.proc.terminate()
        left = [*self._running.items(), *((t, run) for t, (run, _) in self._stopping.items())]
        while left := [(t, run) for t, run in left if run.proc.poll() is None]:
            if self._clock() >= until:
                for task_id, run in left:
                    logger.error("rl supervisor: %s not stopped in %.0f s; killed", task_id, KILL_AFTER_S)
                    run.proc.kill()
                return
            sleep(0.2)

    def _reap_stopping(self, now: float) -> None:
        for task_id, (run, kill_at) in list(self._stopping.items()):
            if run.proc.poll() is not None:
                del self._stopping[task_id]
            elif now >= kill_at:
                run.proc.kill()

    def _stop_finished(self, entries: Mapping[str, Any], now: float) -> None:
        for task_id, key in list(self._aliases.items()):
            entry = entries.get(task_id)
            if entry is None or (entry.status == "retired" and self._is_final(task_id, entry)):
                del self._aliases[task_id]
                self._finished.add(task_id)
                self._retired_routes[task_id] = (key, now + RETIRED_ROUTE_S)
        for task_id, (key, until) in list(self._retired_routes.items()):
            if now >= until:
                del self._retired_routes[task_id]
        for key, run in list(self._running.items()):
            if key.startswith("base:") and key not in self._aliases.values() and key not in self._standing:
                logger.info("rl supervisor: stopping %s (no task left)", key)
                run.proc.terminate()
                del self._running[key]
                self._stopping[key] = (run, now + KILL_AFTER_S)
        for task_id, run in list(self._running.items()):
            entry = entries.get(task_id)
            if entry is None or entry.status != "retired":
                continue
            if self._is_final(task_id, entry):
                logger.info("rl supervisor: stopping %s (final)", task_id)
                run.proc.terminate()
                del self._running[task_id]
                self._stopping[task_id] = (run, now + KILL_AFTER_S)
                self._finished.add(task_id)
                self._restart_at.pop(task_id, None)

    def _deliver_finished(self, entries: Mapping[str, Any]) -> None:
        """Offer each retired pod or Tinker order whose controller has stopped to ``deliveries`` (``rl_orders.pod_delivery``)."""
        if self._deliveries is None:
            return
        for task_id, entry in sorted(entries.items()):
            if (entry.status == "retired" and TRAINING_PARAM in entry.params
                    and not requires_owned_training_runtime(entry.params[TRAINING_PARAM])
                    and task_id not in self._running and task_id not in self._stopping
                    and task_id not in self._aliases and task_id not in self._unchecked
                    and self._deliveries.offer(entry)):
                return

    def _sweep_expired(self, entries: Mapping[str, Any], now: float) -> None:
        """Once an hour, drop the deliveries of retired Tinker orders past their retention (``lora_delivery``)."""
        sweep = getattr(self._deliveries, "sweep", None)
        if sweep is None or (self._swept_at is not None and now - self._swept_at < SWEEP_EVERY_S):
            return
        from reliquary.rl_orders.lora_delivery import is_lora_order

        self._swept_at = now
        sweep([e for _, e in sorted(entries.items()) if e.status == "retired" and is_lora_order(e)], now)

    def _is_final(self, task_id: str, entry: Any) -> bool:
        retired_at = getattr(entry, "retired_at", None)
        if retired_at is not None and self._final.get(task_id) == retired_at:
            return True
        try:
            final = bool(self._final_of(entry))
        except Exception as exc:
            logger.warning("rl supervisor: finality of %s unknown (%r)", task_id, exc)
            return False
        (self._open_bills.discard if final else self._open_bills.add)(task_id)
        if final and self._for_good(entry):
            self._final[task_id] = retired_at
        return final

    def _for_good(self, entry: Any) -> bool:
        """A bill final now stays final: the order retired long enough ago for every job held then to be over. Not a
        training order's: the delivery of its model drops files that its bill is read from."""
        if self._retired_time is None or getattr(entry, "retired_at", None) is None or TRAINING_PARAM in entry.params:
            return False
        try:
            return self._clock() - float(self._retired_time(entry)) >= OPEN_BILL_ALERT_AFTER_S
        except Exception:
            return False

    def _load_final(self) -> dict[str, int]:
        if self._final_path is None:
            return {}
        try:
            final = json.loads(self._final_path.read_text())
            return {str(t): int(r) for t, r in final.items()}
        except FileNotFoundError:
            return {}
        except Exception as exc:                       # whatever it holds, the supervisor starts
            logger.warning("rl supervisor: %s unreadable (%r); every bill is checked again", self._final_path, exc)
            return {}

    def _write_final(self) -> None:
        if self._final_path is None or self._final == self._final_written:
            return
        _write_atomic(self._final_path, json.dumps(self._final, sort_keys=True))
        self._final_written = dict(self._final)

    def _revive_dead(self, now: float) -> None:
        for task_id, run in list(self._running.items()):
            code = run.proc.poll()
            if code is None:
                if now - run.started >= BACKOFF_MAX_S:
                    self._backoff.pop(task_id, None)             # it held: the next death starts over
                continue
            wait = self._backoff.get(task_id, BACKOFF_START_S)
            logger.warning("rl supervisor: %s exited (%s); restart in %.0f s", task_id, code, wait)
            self._backoff[task_id] = min(wait * 2, BACKOFF_MAX_S)
            self._restart_at[task_id] = now + wait
            del self._running[task_id]

    def _start_missing(self, entries: Mapping[str, Any], now: float) -> None:
        if self._registry_watch is not None and not self._registry_watch.ready:
            logger.warning("rl supervisor: no registry catalog served yet; no controller starts")
            return
        for key in self._standing:
            self._ensure_base(key, None, now)
        # What miners may hold work on first, routed at once; then the old retired orders, a few seconds a tick.
        first = {t for t, e in entries.items() if e.status == "active" or t in self._routed_before}
        self._start_tasks({t: entries[t] for t in first}, now)
        self._read_models(entries)
        self._note_order(entries)
        self._choose_default(entries)
        self._write_map()
        self._start_tasks({t: e for t, e in entries.items() if t not in first}, now, budget_s=FINAL_CHECKS_S)

    def _start_tasks(self, entries: Mapping[str, Any], now: float, budget_s: float = float("inf")) -> None:
        began = time.monotonic()
        for task_id, entry in sorted(entries.items()):
            market_order = entry.params.get("base_market") is True and TRAINING_PARAM not in entry.params
            if (entry.status not in ("active", "retired")
                    or (not market_order and (TRAINING_PARAM not in entry.params
                                              or requires_owned_training_runtime(entry.params[TRAINING_PARAM])))
                    or task_id in self._running or task_id in self._stopping
                    or self._restart_at.get(task_id, 0.0) > now):
                continue
            if entry.status == "retired":
                if task_id in self._finished:
                    continue
                checked = task_id in self._aliases             # by ``_stop_finished``, this tick
                if not checked and time.monotonic() - began >= budget_s:
                    self._unchecked.add(task_id)
                    continue
                self._unchecked.discard(task_id)
                if not checked and self._is_final(task_id, entry):
                    self._finished.add(task_id)
                    self._restart_at.pop(task_id, None)
                    continue                   # a retired task runs on until its bill is final
            key = self._base_market_of(entry)
            if key is not None:
                self._start_base(task_id, key, entry, now)
                continue
            if task_id not in self._unserved:  # only a base's market serves a task
                self._unserved.add(task_id)
                logger.warning("rl supervisor: %s is on no base market; not started", task_id)

    def _start_base(self, task_id: str, key: str, entry: Any, now: float) -> None:
        if task_id in self._finished:
            return
        if self._ensure_base(key, entry, now):
            self._aliases[task_id] = key

    def _ensure_base(self, key: str, entry: Any, now: float) -> bool:
        """The base's market process runs (started now if it can be): whether it does."""
        if key in self._running:
            return True
        if key in self._stopping or self._restart_at.get(key, 0.0) > now:
            return False
        port = self._free_port()
        if port is None:
            logger.error("rl supervisor: no free port for %s", key)
            return False
        try:
            proc = self._spawn(key, port, entry)
        except OSError as exc:
            logger.error("rl supervisor: cannot start %s (%r)", key, exc)
            self._restart_at[key] = now + self._backoff.get(key, BACKOFF_START_S)
            return False
        self._restart_at.pop(key, None)
        self._running[key] = _Running(proc, port, now)
        return True

    def _visible(self) -> dict[str, "_Running"]:
        """The tasks the front routes: each controller's own, and each base market's tasks on its port."""
        out = {t: r for t, r in self._running.items() if not t.startswith("base:")}
        out.update({t: self._running[k] for t, k in self._aliases.items() if k in self._running})
        return out

    def _read_models(self, entries: Mapping[str, Any]) -> None:
        self._models = {t: m for t in self._visible() if (m := task_model(entries.get(t))) is not None}

    def _load_order(self) -> list[str]:
        if self._order_path is None:
            return []
        try:
            order = json.loads(self._order_path.read_text())
            return [str(t) for t in order] if isinstance(order, list) else []
        except (OSError, ValueError):
            return []

    def _note_order(self, entries: Mapping[str, Any]) -> None:
        known = [t for t in self._order if t in entries]
        new = sorted(t for t, e in entries.items() if TRAINING_PARAM in e.params and t not in known)
        if known + new == self._order:
            return
        self._order = known + new
        if self._order_path is not None:
            _write_atomic(self._order_path, json.dumps(self._order))

    def _kept(self, task_id: str | None, entries: Mapping[str, Any] | None) -> bool:
        if task_id is None or task_id in self._finished or (entries is not None and task_id not in entries):
            return False
        return task_id in self._visible() or task_id in self._restart_at

    def _choose_default(self, entries: Mapping[str, Any] | None) -> None:
        if self._kept(self._default_task, entries):
            self._chosen = self._default_task
        elif not self._kept(self._chosen, entries):
            rank = {t: i for i, t in enumerate(self._order)}
            visible = self._visible()

            def last(task_id: str) -> int:
                """Active tasks first, then retired ones, those of a base that is not served at the end."""
                retired = getattr((entries or {}).get(task_id), "status", None) == "retired"
                return retired + (retired and self._aliases.get(task_id) not in self._standing)

            self._chosen = min(visible, key=lambda t: (last(t), rank.get(t, len(rank)), visible[t].started, t),
                               default=None)

    def _alert_open_bills(self, entries: Mapping[str, Any], now: float) -> None:
        """Each bill still not final a day after its task retired, logged hourly: until it is, the platform neither
        charges the customer nor gives the rest back."""
        if self._retired_time is None:
            return
        for task_id in sorted(self._open_bills):
            if task_id not in entries:
                self._open_bills.discard(task_id)
                continue
            last = self._alerted_at.get(task_id)
            if last is not None and now - last < OPEN_BILL_ALERT_EVERY_S:
                continue
            try:
                age = now - float(self._retired_time(entries[task_id]))
            except Exception as exc:
                logger.warning("rl supervisor: retirement of %s unknown (%r)", task_id, exc)
                continue
            if age >= OPEN_BILL_ALERT_AFTER_S:
                self._alerted_at[task_id] = now
                logger.error("rl supervisor: %s retired %.0f h ago and its bill is still not final",
                             task_id, age / 3600)

    def _write_map(self) -> None:
        body = json.dumps({"default": self._chosen,
                           "tasks": {t: {"port": r.port, "run": t,
                                         **({"model": self._models[t]} if t in self._models else {})}
                                     for t, r in sorted(self._visible().items())},
                           # Routed, not listed: a retired market order's address, for the leases taken through it.
                           "retired": {t: {"port": self._running[k].port}
                                       for t, (k, _) in sorted(self._retired_routes.items()) if k in self._running},
                           # Every running base market, standing or not, by model@revision: the audit relay's targets.
                           "bases": {k[len("base:"):]:
                                     {"port": r.port, "model": k[len("base:"):].rpartition("@")[0],
                                      "revision": k.rpartition("@")[2]}
                                     for k, r in sorted(self._running.items()) if k.startswith("base:")}},
                          sort_keys=True)
        if body == self._written:
            return
        _write_atomic(self._map_path, body)
        self._written = body


def run_until_stopped(supervisor: Supervisor) -> None:
    """Ticks until SIGTERM or SIGINT, then ``shutdown``. A container's first process that does not handle SIGTERM never
    gets it: ``docker stop`` waited out its delay, then killed everything."""
    def stop(signum, _frame) -> None:
        raise SystemExit(0)

    for name in (signal.SIGTERM, signal.SIGINT):
        signal.signal(name, stop)
    try:
        while True:
            supervisor.tick()
            time.sleep(TICK_S)
    finally:
        for name in (signal.SIGTERM, signal.SIGINT):
            signal.signal(name, signal.SIG_IGN)
        supervisor.shutdown()


def _write_atomic(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(body)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def task_model(entry: Any) -> dict | None:
    """The model a task trains (its carried contract's, else its profile's): ``{"id", "revision"}``, or None."""
    from reliquary.protocol.profiles import profile_from_contract, resolve_protocol_profile

    if entry is None:
        return None
    from reliquary.tinker_market.task import tinker_model

    tinker = tinker_model(entry)
    if tinker is not None:
        return tinker
    try:
        contract = getattr(entry, "contract", None)
        if contract:
            profile = profile_from_contract(contract)
        elif getattr(entry, "profile_id", None):
            profile = resolve_protocol_profile(entry.profile_id)
        else:
            return None
    except (ValueError, KeyError, TypeError):
        return None
    return {"id": str(profile.model_id), "revision": str(profile.model_revision)}


CHILD_DROPPED_ENV = ("RELIQUARY_RL_TRAINER_TOKEN", "RELIQUARY_RL_TRAINER_BIND")
# A listed base's market only: one started to close its orders' bills plays no episode, and opens no session.
SANDBOX_KEY_ENV = ("RELIQUARY_SANDBOX_VALIDATOR_KEY_FILE", "RELIQUARY_SANDBOX_VALIDATOR_KEY_ID")
PROFILE_ENV = ("RELIQUARY_PROTOCOL_PROFILE", "RELIQUARY_TASK_CONTRACT")


def subprocess_spawn(command: list[str], state_dir: Path, env: Mapping[str, str]) -> Callable[..., Any]:
    """Start a base's market on loopback with the wallet options of ``command``, in its own state directory."""
    def spawn(task_id: str, port: int, entry: Any = None) -> Any:
        from reliquary.tinker_market.task import base_market_command

        if task_id.startswith("base:"):
            # A base's market: every Tinker order of the base, on one loopback port behind the front.
            model, _, revision = task_id[len("base:"):].rpartition("@")
            dropped = CHILD_DROPPED_ENV + (() if model in listed_bases(env) else SANDBOX_KEY_ENV)
            log = open(state_dir / f"{task_id.replace('/', '_')}.log", "ab")
            try:
                return subprocess.Popen(
                    base_market_command(command, model_id=model, revision=revision, port=port,
                                        state_dir=state_dir / task_id.replace("/", "_")),
                    env={k: v for k, v in env.items() if k not in dropped},
                    stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            finally:
                log.close()
        raise OSError(f"{task_id} is not a base market")
    return spawn


BASE_MARKETS_ENV = "RELIQUARY_BASE_MARKETS"     # comma list of base model ids served by one market per base


def listed_bases(env: Mapping[str, str]) -> set[str]:
    return {b.strip() for b in str(env.get(BASE_MARKETS_ENV, "")).split(",") if b.strip()}


def base_market_from_env(env: Mapping[str, str]) -> Callable[[Any], str | None]:
    """The supervisor's ``base_market_of``: a Tinker order, or an eval or batch order intake gave a market
    (``params.base_market``, its model from its contract), on a listed base runs in its base's market process.
    A retired one does on any base: only that market can make its bill final, and its base may have left the list
    since (the supervisor asks only while the bill is not final)."""
    bases = listed_bases(env)

    def of(entry: Any) -> str | None:
        from reliquary.tinker_market.task import tinker_model

        retired = getattr(entry, "status", None) == "retired"
        if not bases and not retired:
            return None
        model = tinker_model(entry)
        if model is None and (getattr(entry, "params", None) or {}).get("base_market") is True:
            model = task_model(entry)
        return f"base:{model['id']}@{model['revision']}" if model and (retired or model["id"] in bases) else None
    return of


def standing_bases_from_env(env: Mapping[str, str]) -> tuple[str, ...]:
    """The listed bases (``BASE_MARKETS_ENV``) the model registry knows, as market keys at its revision: their
    markets run from the supervisor's start, orders or not."""
    from reliquary.models.registry import family_for_repo

    keys = []
    for repo in sorted(listed_bases(env)):
        family = family_for_repo(repo)
        base = next((b for b in (family.bases if family is not None else ()) if b.repo == repo), None)
        if base is not None:
            keys.append(f"base:{repo}@{base.revision}")
    return tuple(keys)


class StateLocked(RuntimeError):
    """Another supervisor holds the state directory."""


def lock_state_dir(state_dir: Path) -> Any:
    """Hold ``<state_dir>/supervisor.lock`` for the process lifetime: close the returned file to release."""
    import fcntl

    state_dir.mkdir(parents=True, exist_ok=True)
    handle = open(state_dir / "supervisor.lock", "w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        handle.close()
        raise StateLocked(f"another supervisor holds {state_dir}") from exc
    return handle


def read_registry_entries() -> Mapping[str, Any]:
    import asyncio

    from reliquary.infrastructure import task_registry_store

    return asyncio.run(task_registry_store.read_registry(strict=False))[0]


def admin_final(entry: Any, *, records: Any = None) -> bool:
    """The admin's own ``final`` for a training task (the spend route's rule, on the summary in the bucket). An eval
    or batch order of a base market writes no spend summary: it is final once retired and its job drained (every
    submission judged, every verdict settled; ``stored_job_counts`` on ``records``, default the bucket's)."""
    if entry.status != "retired":
        return False
    if (getattr(entry, "params", None) or {}).get("base_market") is True and TRAINING_PARAM not in entry.params:
        import asyncio

        from reliquary.validator.corpus_job_status import stored_job_counts

        if records is None:
            from reliquary.infrastructure.corpus_record_store import BucketRecordStore

            records = BucketRecordStore()
        return bool(asyncio.run(stored_job_counts(records, entry.job_id))["drained"])
    from reliquary.admin.service import _round_time
    from reliquary.admin.training import training_spend
    from reliquary.validator import rl_spend

    if entry.retired_at is None:
        return False
    summary = rl_spend.read_spend(entry.task_id)           # a training task's run is its task id
    if summary is None or summary.get("task_id") != entry.task_id:
        return False
    return bool(training_spend(entry, summary, retired_time=_round_time(int(entry.retired_at)))["final"])


__all__ = ["DEFAULT_TASK_ENV", "StateLocked", "Supervisor", "TICK_S", "admin_final", "lock_state_dir",
    "read_registry_entries", "subprocess_spawn"]
