"""A managed LoRA RL order's loop: the cookbook's RL loop on the order's gateway, stopped by the order.

The supervisor (``reliquary rl lora-loops``) writes ``<state>/<task>/spec.json`` and runs, with the loop key in
``TINKER_API_KEY``::

    python -m reliquary.lora_rl.loop --spec <state>/<task>/spec.json

The loop stops at a customer cancel, a market stop, the deadline less the final-save margin, or the token budget
less the batches still sampling; it then saves ``final`` (state and sampler weights). A restarted process resumes from
the last record of ``<log_path>/checkpoints.jsonl`` (the cookbook's own resume). Only the newest periodic saves are kept (the
older ones are deleted through the gateway: the market caps what one order holds). Exit codes: 0 after the final save, 3 if
the final save failed, 1 on any other error.
"""
from __future__ import annotations

import argparse
import faulthandler
import asyncio
import dataclasses
import json
import logging
import os
import threading
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from reliquary.lora_rl.cooldown import BOOK_FILE
from reliquary.lora_rl.metrics import group_measurements, metric_step, step_configuration
from reliquary.lora_rl.registry_rl import build_classes, coalesce_cookbook_sampling

logger = logging.getLogger(__name__)

# Seconds before the deadline at which the loop stops, so that the final save lands before the market stops.
FINAL_SAVE_MARGIN_S = 900.0
# Before a step's spend is measured, an agentic rollout is taken as this many turns of the completion cap.
AGENTIC_TURNS_ESTIMATE = 4
RECIPE_NAME = "reliquary_lora_rl"
SESSIONS_FILE = "sessions.json"     # the loop's share of the host's sandbox sessions (``agentic_rl.SessionBudget``)
# Asynchronous RL: the miners sample the next step while the pod trains this one. A step trains groups sampled
# about this many steps back; the gateway's draw gate (match floor) holds the miners to the recent adapters.
SAMPLING_STEPS_AHEAD = 1
# The async loss: clipped, so stale groups stay stable, and verified by the gateway (its substituted losses).
ASYNC_LOSS_FN = "ppo"
# The dataset's length: the run ends on a stop, not on running out of batches.
MAX_BATCHES = 1_000_000
EXIT_SAVE_FAILED = 3
# Once a stop is due, how long the loop waits for the step in flight to end before cancelling it, how long the
# cancelled step may take to unwind, and how long the final save may take. The worst case from the stop being due to
# the save's end: the poll that sees it (every_s 15 + its 60 s timeout) + STEP_GRACE_S + one more 15 s wait (no poll
# once due) + CANCEL_WAIT_S + SAVE_TIMEOUT_S = 75 + 480 + 15 + 60 + 240 = 870 s, within FINAL_SAVE_MARGIN_S and the
# platform's 900 s wait after a cancel (LORA_LOOP_STOP_WAIT_S).
STEP_GRACE_S = 480.0
CANCEL_WAIT_S = 60.0
SAVE_TIMEOUT_S = 240.0
POLL_TIMEOUT_S = 60.0
CLOSE_TIMEOUT_S = 30.0
# One delete of an old periodic save (the gateway waits for the step in flight); past it, retried at the next poll.
PRUNE_TIMEOUT_S = 600.0
PRUNED_FILE = "pruned.json"


class FinalSaveFailed(RuntimeError):
    """The loop stopped but its ``final`` save could not be made."""


class LoopStopped(Exception):
    """Raised by the step gate before step ``batch`` is trained: the run ends between two steps."""

    def __init__(self, reason: str, batch: int) -> None:
        super().__init__(f"{reason} before batch {batch}")
        self.reason, self.batch = reason, batch


LONG_REPLY_TOKENS = 8192


def _save_every(lora: Mapping[str, Any]) -> int:
    """Every step when replies are long or episodes: a save takes about a minute, such a step ten or more."""
    slow = (int(lora["training"]["max_completion_tokens"]) >= LONG_REPLY_TOKENS
            or any(e.get("episode") for e in lora["environments"]))
    return 1 if slow else 5


@dataclass(frozen=True)
class LoopSpec:
    task_id: str
    base_url: str
    model: str
    renderer: str
    environments: tuple[tuple[str, int, int], ...]   # (name, share_bps, max_new_tokens)
    group_size: int
    groups_per_batch: int
    learning_rate: float
    lora_rank: int
    max_completion_tokens: int
    temperature: float
    max_tokens: int | None
    deadline_at: float
    account: str | None
    log_path: str
    seed: int = 0
    save_every: int = 5          # a restart resumes from the last save: at most 4 steps redone (``_save_every``)
    model_revision: str | None = None
    # An agentic env's episode block (``customer_env.rl_episodes.episode_block``), by env name.
    episodes: dict[str, dict] = dataclasses.field(default_factory=dict)
    # A native env's registry version (``environment.native_versions``), by env name: its grader is the served one.
    versions: dict[str, str] = dataclasses.field(default_factory=dict)

    @classmethod
    def from_admin(cls, row: Mapping[str, Any], *, log_root: Path) -> LoopSpec:
        """From a ``GET /admin/v1/training/lora`` row."""
        lora, training = row["lora"], row["lora"]["training"]
        return cls(task_id=row["task_id"], base_url=lora["gateway_url"], model=row["model"],
                   model_revision=row.get("model_revision"),
                   episodes={e["name"]: dict(e["episode"]) for e in lora["environments"] if e.get("episode")},
                   versions={e["name"]: str(e["version"]) for e in lora["environments"] if e.get("version")},
                   renderer=lora["renderer"],
                   environments=tuple((e["name"], int(e["share_bps"]), int(e["max_new_tokens"]))
                                      for e in lora["environments"]),
                   group_size=int(training["group_size"]), groups_per_batch=int(training["groups_per_batch"]),
                   learning_rate=float(training["learning_rate"]), lora_rank=int(training["lora_rank"]),
                   max_completion_tokens=int(training["max_completion_tokens"]),
                   temperature=float(training["temperature"]),
                   max_tokens=None if row.get("max_tokens") is None else int(row["max_tokens"]),
                   deadline_at=float(row["deadline_at"]), account=row.get("account"),
                   save_every=_save_every(lora),
                   log_path=str(Path(log_root) / row["task_id"]))

    def to_dict(self) -> dict[str, Any]:
        out = dataclasses.asdict(self)
        out["environments"] = [list(e) for e in self.environments]
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LoopSpec:
        return cls(**{**data, "environments": tuple((str(n), int(b), int(m)) for n, b, m in data["environments"])})

    def max_live_sessions(self) -> int:
        """Sandbox sessions the loop holds at most: one per rollout of the batches sampling at once."""
        return (SAMPLING_STEPS_AHEAD + 1) * self.groups_per_batch * self.group_size


def write_spec_file(path: Path, spec: LoopSpec, *, admin_url: str, admin_secret: bytes) -> None:
    """``spec.json`` (mode 0600: it carries the admin secret), replaced atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps({"loop": spec.to_dict(), "admin_url": admin_url, "admin_secret": admin_secret.decode()},
                      sort_keys=True).encode()
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.fchmod(fd, 0o600)
        os.write(fd, body)
    finally:
        os.close(fd)
    os.replace(tmp, path)


def read_spec_file(path: Path) -> tuple[LoopSpec, str, bytes]:
    """``(spec, admin_url, admin_secret)`` from ``spec.json``."""
    data = json.loads(Path(path).read_text())
    return LoopSpec.from_dict(data["loop"]), str(data["admin_url"]), str(data["admin_secret"]).encode()


def stop_reason(spec: LoopSpec, *, now: float, tokens_used: int, stop_requested: bool,
                market_stopped: bool, batch_tokens: int | None = None) -> str | None:
    """Why the loop stops now, or None. The token stop keeps in hand the tokens of the batches sampling can still
    be on when the next step is refused: the one being trained and the ones sampled ahead of it. A single-turn
    mix's batch is its completion cap per rollout; an agentic mix's is what a step was measured to spend
    (``batch_tokens``, turn inputs counted), before any measure ``AGENTIC_TURNS_ESTIMATE`` turns per rollout
    (an episode's worst case would keep an order from starting)."""
    if stop_requested:
        return "cancel"
    if market_stopped:
        return "market_stopped"
    if now >= spec.deadline_at - FINAL_SAVE_MARGIN_S:
        return "deadline"
    batch = spec.groups_per_batch * spec.group_size * spec.max_completion_tokens
    if spec.episodes:
        batch = int(batch_tokens) if batch_tokens else batch * AGENTIC_TURNS_ESTIMATE
    if spec.max_tokens is not None and tokens_used >= spec.max_tokens - (SAMPLING_STEPS_AHEAD + 1) * batch:
        return "max_tokens"
    return None


def admin_poll(admin, task_id: str) -> Callable[[], Awaitable[dict]]:
    """``GET /admin/v1/training/lora/{task_id}/loop-poll``, off the event loop."""
    path = f"/admin/v1/training/lora/{task_id}/loop-poll"

    async def poll() -> dict:
        return await asyncio.to_thread(admin.json, "GET", path)

    return poll


def cookbook_config(spec: LoopSpec):
    """The cookbook's asynchronous ``rl.train.Config`` for ``spec``: the mix as ``name:share_bps``, each env's
    length. Each rollout samples from the adapter it started with (the market serves one adapter per job)."""
    from tinker_cookbook.rl.train import AsyncConfig, Config

    *_, Builder = build_classes()
    mix = ",".join(f"{name}:{bps}" for name, bps, _ in spec.environments)
    lengths = json.dumps({name: length for name, _, length in spec.environments}, sort_keys=True)
    builder = Builder(envs=mix, lengths=lengths, account=spec.account, groups_per_batch=spec.groups_per_batch,
                      group_size=spec.group_size, model_name_for_tokenizer=spec.model, renderer_name=spec.renderer,
                      n_batches=MAX_BATCHES, seed=spec.seed, episodes=json.dumps(spec.episodes, sort_keys=True),
                      versions=json.dumps(spec.versions, sort_keys=True),
                      task_id=spec.task_id, model_revision=spec.model_revision,
                      max_live_sessions=spec.max_live_sessions(),
                      sessions_file=str(Path(spec.log_path) / SESSIONS_FILE) if spec.episodes else None,
                      book_file=str(Path(spec.log_path) / BOOK_FILE))
    return Config(learning_rate=spec.learning_rate, dataset_builder=builder, model_name=spec.model,
                  recipe_name=RECIPE_NAME, renderer_name=spec.renderer, lora_rank=spec.lora_rank,
                  max_tokens=spec.max_completion_tokens, temperature=spec.temperature, log_path=spec.log_path,
                  base_url=spec.base_url, eval_every=0, save_every=spec.save_every,
                  async_config=AsyncConfig(groups_per_batch=spec.groups_per_batch,
                                           sampling_steps_ahead=SAMPLING_STEPS_AHEAD, loss_fn=ASYNC_LOSS_FN,
                                           inflight_weight_updates=False))


class _StepGate:
    """While active, runs ``gate(step)`` before each training step of the cookbook (its
    ``do_train_step_and_get_sampling_client``): a stop raises ``LoopStopped`` there, between two steps. Not in the
    dataset: the async dataloader draws batches ahead, while a step is in flight."""

    NAME = "do_train_step_and_get_sampling_client"

    def __init__(self, train_module, gate: Callable[[int], None], *, max_tokens: int | None = None) -> None:
        self.train, self.gate = train_module, gate
        self.max_tokens = max_tokens
        self._original = None

    def __enter__(self) -> _StepGate:
        original = self._original = getattr(self.train, self.NAME)
        drop = self._drop = getattr(self.train, "drop_constant_reward_group", None)
        rejected = 0
        finished = None

        def counted_drop(trajectory_group, *args, **kwargs):
            nonlocal rejected
            kept = drop(trajectory_group, *args, **kwargs)
            if trajectory_group is not None and kept is None:
                rejected += 1
            return kept

        async def gated(config, i_batch, *args, **kwargs):
            nonlocal finished, rejected
            self.gate(i_batch)
            started = time.monotonic()
            dropped, rejected = rejected, 0
            result = await original(config, i_batch, *args, **kwargs)
            previous, finished = finished, time.monotonic()
            if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], dict):
                # The cookbook merges these scalars into this step's metrics.jsonl.
                # No network IO and no trajectories or customer config leave the process.
                metrics = result[1]
                metrics["reliquary/observed_at"] = time.time()
                if previous is None:
                    metrics["reliquary/attempt_start"] = 1
                elif finished > previous:
                    metrics["reliquary/step_s"] = finished - previous
                    metrics["reliquary/wait_s"] = started - previous
                try:
                    metrics.update(step_configuration(config, self.max_tokens))
                    loops = kwargs.get("rollout_loops_P", args[4] if len(args) > 4 else [])
                    groups = kwargs.get("trajectory_groups_P", args[5] if len(args) > 5 else None)
                    if groups is not None:
                        metrics["reliquary/groups_accepted"] = len(groups)
                        if drop is not None:
                            metrics["reliquary/groups_rejected"] = dropped
                        metrics.update(group_measurements(loops, groups))
                except Exception:  # noqa: BLE001 - optional telemetry cannot invalidate a completed update
                    logger.warning("Incomplete LoRA step telemetry at batch %s", i_batch)
            return result

        if drop is not None:
            self.train.drop_constant_reward_group = counted_drop
        setattr(self.train, self.NAME, gated)
        return self

    def __exit__(self, *exc) -> None:
        setattr(self.train, self.NAME, self._original)
        if self._drop is not None:
            self.train.drop_constant_reward_group = self._drop


_MISSING = object()


class _ClientCapture:
    """While active, keeps the training client the cookbook creates (fresh or resumed) and, once stopping,
    holds back the service client's close (the cancel unwinds the cookbook's ``with``) until the final save."""

    WRAPPED = ("create_lora_training_client", "create_training_client_from_state_with_optimizer")

    def __init__(self, service_class, *, train_unembed: bool | None = None) -> None:
        self.service_class = service_class
        self.train_unembed = train_unembed      # None: the cookbook's own default
        self.training_client = None
        self.stopping = False
        self._deferred: list[Callable[[], Any]] = []
        self._saved: dict[str, Any] = {}

    def __enter__(self) -> _ClientCapture:
        cls = self.service_class
        for name in (*self.WRAPPED, "__exit__"):
            self._saved[name] = cls.__dict__.get(name, _MISSING)
        for name in self.WRAPPED:
            if hasattr(cls, name):
                setattr(cls, name, self._capturing(getattr(cls, name)))
        setattr(cls, "__exit__", self._deferring(cls.__exit__))
        return self

    def __exit__(self, *exc) -> None:
        cls = self.service_class
        for name, original in self._saved.items():
            if original is _MISSING:
                if name in cls.__dict__:
                    delattr(cls, name)
            else:
                setattr(cls, name, original)
        deferred, self._deferred = self._deferred, []
        if deferred:
            closer = threading.Thread(target=_close_all, args=(deferred,), daemon=True)
            closer.start()
            closer.join(CLOSE_TIMEOUT_S)        # a session stuck on a lost request must not hold the exit

    def _capturing(self, create):
        def call(client, *args, **kwargs):
            if self.train_unembed is not None and getattr(create, "__name__", "") == "create_lora_training_client":
                kwargs.setdefault("train_unembed", self.train_unembed)
            pending = create(client, *args, **kwargs)

            async def captured():
                self.training_client = await pending
                return self.training_client

            return captured()

        return call

    def _deferring(self, original_exit):
        def exit_(client, exc_type, exc, tb):
            if self.stopping:
                self._deferred.append(lambda: original_exit(client, exc_type, exc, tb))
                return None
            return original_exit(client, exc_type, exc, tb)

        return exit_


def _close_all(closes: list[Callable[[], Any]]) -> None:
    for close in closes:
        try:
            close()
        except Exception:  # noqa: BLE001 - the save is made or failed already; a close only reports the status
            logger.exception("closing the training session failed")


class _StopState:
    """The latest poll and the loop's own sampled-token count. ``tokens_used`` is the larger of the two: the polled
    count only holds verified tokens and is published every few minutes, the local one is current. ``base`` is
    the sampled total of the checkpoint the run resumed from."""

    def __init__(self, spec: LoopSpec, local: Callable[[], int], *, base: int = 0,
                 spent: Callable[[], int] | None = None) -> None:
        self.spec, self.local, self.base = spec, local, base
        self.polled: Mapping[str, Any] = {}
        self.on_stop: Callable[[], None] = lambda: None
        # ``spent``: tokens sampled and sent so far (inputs counted); its growth between two steps is a batch.
        self.spent, self._spent_at, self._steps = spent, None, []
        self.batch_tokens: int | None = None

    def tokens_used(self) -> int:
        return max(self.base + self.local(), int(self.polled.get("tokens_used") or 0))

    def reason(self) -> str | None:
        return stop_reason(self.spec, now=time.time(), tokens_used=self.tokens_used(),
                           stop_requested=bool(self.polled.get("stop_requested")),
                           market_stopped=bool(self.polled.get("market_stopped")), batch_tokens=self.batch_tokens)

    def _measure(self) -> None:
        if self.spent is None:
            return
        now = int(self.spent())
        if self._spent_at is not None:
            self._steps = [*self._steps[-1:], now - self._spent_at]
            self.batch_tokens = max(self._steps)        # the larger of the last two steps
        self._spent_at = now

    def gate(self, batch: int) -> None:
        self._measure()
        reason = self.reason()
        if reason is not None:
            self.on_stop()
            raise LoopStopped(reason, batch)


def lora_train_unembed(model: str) -> bool | None:
    """False for a family whose gateway serves native LoRA targets (no LM head: it refuses ``train_unembed=True``,
    the cookbook's default); None, the cookbook's default, otherwise."""
    from reliquary.models.registry import family_for_repo

    family = family_for_repo(model)
    return False if family is not None and family.lora is not None and family.lora.native_targets else None


def prunable(records: list[Mapping[str, Any]], keep: int) -> list[str]:
    """The tinker paths of the periodic saves older than the newest ``keep`` (``checkpoints.jsonl`` records, by name
    in order of last appearance); ``final`` is never one of them."""
    order: list[str] = []
    paths: dict[str, list[str]] = {}
    for record in records:
        name = record.get("name")
        if not isinstance(name, str) or name == "final" or record.get("final"):
            continue
        if name in order:
            order.remove(name)
            paths[name] = []                    # a re-save of the name: the newest record holds it
        order.append(name)
        paths.setdefault(name, []).extend(
            p for p in (record.get("state_path"), record.get("sampler_path")) if isinstance(p, str) and p)
    kept = set(order[-keep:]) if keep > 0 else set()
    out: list[str] = []
    for name in order:
        if name not in kept:
            out.extend(p for p in paths[name] if p not in out)
    return out


def _gone(error: BaseException) -> bool:
    """A delete answered 404 (deleted already) or 400 (a save the gateway cannot delete, e.g. a lost pod's): done
    here; the market's commit evicts what is left (``tinker_market.checkpoints``)."""
    return getattr(error, "status_code", None) in (400, 404)


class _Pruner:
    """Deletes the loop's periodic saves past the newest ``keep`` through the gateway, one pass at a time on a daemon
    thread (a delete waits for the step in flight); the paths done are kept in ``<log_path>/pruned.json``."""

    def __init__(self, log_path: str, delete: Callable[[str], None], keep: int) -> None:
        self.log_path, self.delete, self.keep = Path(log_path), delete, keep
        self._file = self.log_path / PRUNED_FILE
        try:
            self.done: set[str] = set(json.loads(self._file.read_text()))
        except (OSError, ValueError, TypeError):
            self.done = set()
        self._thread: threading.Thread | None = None

    def due(self) -> list[str]:
        records = []
        try:
            lines = (self.log_path / "checkpoints.jsonl").read_text().splitlines()
        except OSError:
            return []
        for line in lines:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                records.append(row)
        return [p for p in prunable(records, self.keep) if p not in self.done]

    def kick(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        paths = self.due()
        if paths:
            self._thread = threading.Thread(target=self._run, args=(paths,), daemon=True)
            self._thread.start()

    def _run(self, paths: list[str]) -> None:
        for path in paths:
            try:
                self.delete(path)
            except Exception as error:  # noqa: BLE001 - retried at the next pass
                if not _gone(error):
                    logger.warning("could not delete the old save %s (%r); retrying later", path, error)
                    return
            self.done.add(path)
            tmp = self._file.with_name(self._file.name + ".tmp")
            tmp.write_text(json.dumps(sorted(self.done)))
            os.replace(tmp, self._file)
            logger.info("deleted the old save %s", path)


def gateway_delete(base_url: str, api_key: str) -> Callable[[str], None]:
    """Delete a save through the order's gateway (``DELETE /api/v1/training_runs/{model}/checkpoints/{id}``)."""
    clients: list[Any] = []

    def delete(path: str) -> None:
        import tinker

        if not clients:
            clients.append(tinker.RestClient(base_url=base_url, api_key=api_key))
        clients[0].delete_checkpoint_from_tinker_path(path).result(timeout=PRUNE_TIMEOUT_S)

    return delete


def _resumed_sampled_tokens(log_path: str) -> int:
    from tinker_cookbook import checkpoint_utils

    record = checkpoint_utils.get_last_checkpoint(log_path)
    return int((record.get("cumulative_tokens", {}) or {}).get("sampled", 0)) if record else 0


def _resume_batch(log_path: str) -> int:
    """The batch after the last logged step: the final record's ``batch`` after a cancel mid step (the stop between
    steps knows it exactly). The step in flight may have been applied already: a resume from ``final`` would then
    train it again."""
    last = None
    metrics = Path(log_path) / "metrics.jsonl"
    if metrics.exists():
        for line in metrics.read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if (step := metric_step(row)) is not None:
                last = step
    return 0 if last is None else last + 1


async def run_loop(spec: LoopSpec, **kwargs) -> str:
    """``_run_loop``; at its end, however it ends, the sandbox sessions of its agentic envs still live are closed
    (a finished order's loop never restarts to release them)."""
    try:
        return await _run_loop(spec, **kwargs)
    finally:
        if spec.episodes:
            from reliquary.lora_rl import agentic_rl

            try:
                await asyncio.wait_for(agentic_rl.release_sessions(), CLOSE_TIMEOUT_S)
            except Exception:  # noqa: BLE001 - they lapse on their own
                logger.exception("the loop's sandbox sessions were not released")


async def _run_loop(spec: LoopSpec, *, api_key: str, poll: Callable[[], Awaitable[Mapping[str, Any]]],
                   every_s: float = 15.0, step_grace_s: float = STEP_GRACE_S,
                   save_timeout_s: float = SAVE_TIMEOUT_S, cancel_wait_s: float = CANCEL_WAIT_S,
                   delete_checkpoint: Callable[[str], None] | None = None) -> str:
    """Train until a stop (then save ``final`` and return its reason) or until the cookbook ends (``"completed"``:
    the cookbook made its own final save). ``FinalSaveFailed`` when the stop's save fails or times out.

    A stop ends the run between two steps: the step gate raises ``LoopStopped`` before the next step is trained
    (the rollouts still sampling are dropped), so no training request is cut in half (a request cancelled while it
    is submitted leaves the client's request order with a gap that every later request, the save included, waits
    on). Only when the step in flight has not
    ended ``step_grace_s`` after the stop is due is it cancelled (and given ``cancel_wait_s`` to unwind; still running
    after that, the save is tried all the same); the save is bounded by ``save_timeout_s``.

    While it trains, the periodic saves past the newest ``MANAGED_PERIODIC_KEPT`` are deleted (``delete_checkpoint``,
    by default through the gateway): the market caps what one order holds."""
    import tinker
    from tinker_cookbook import checkpoint_utils
    from tinker_cookbook.rl import train

    from reliquary.tinker_market.checkpoints import MANAGED_PERIODIC_KEPT

    os.environ["TINKER_API_KEY"] = api_key
    Path(spec.log_path).mkdir(parents=True, exist_ok=True)
    coalescer = coalesce_cookbook_sampling()    # one sample job per group, not per sequence; counts what it sampled
    stop = _StopState(spec, lambda: coalescer.sampled_tokens, base=_resumed_sampled_tokens(spec.log_path),
                      spent=lambda: coalescer.sampled_tokens + coalescer.input_tokens)
    config = cookbook_config(spec)
    pruner = _Pruner(spec.log_path, delete_checkpoint or gateway_delete(spec.base_url, api_key), MANAGED_PERIODIC_KEPT)
    with (
        _ClientCapture(tinker.ServiceClient, train_unembed=lora_train_unembed(spec.model)) as capture,
        _StepGate(train, stop.gate, max_tokens=spec.max_tokens),
    ):
        stop.on_stop = lambda: setattr(capture, "stopping", True)
        task = asyncio.create_task(train.main(config))
        due_at = None
        try:
            while True:
                done, _ = await asyncio.wait({task}, timeout=every_s)
                if done:
                    break
                if due_at is None:              # once due, the reason stands: no poll delays the cancel
                    pruner.kick()
                    try:
                        stop.polled = await asyncio.wait_for(poll(), timeout=max(every_s * 4, POLL_TIMEOUT_S))
                    except Exception as error:  # noqa: BLE001 - an admin blip does not end the run; the rest still does
                        logger.warning("loop poll failed (%s)", error)
                if due_at is None and stop.reason() is not None:
                    due_at = time.monotonic()
                    logger.info("stop due for %s (%s): ending after the step in flight", spec.task_id, stop.reason())
                if due_at is not None and time.monotonic() - due_at >= step_grace_s:
                    logger.warning("the step in flight did not end within %.0f s: cancelling it", step_grace_s)
                    capture.stopping = True
                    task.cancel()
                    await asyncio.wait({task}, timeout=cancel_wait_s)
                    break
        finally:
            if not task.done():
                task.cancel()
        unwinding = not task.done()             # a cancelled step still unwinding: the save is tried all the same
        if unwinding:
            logger.warning("the cancelled step did not unwind within %.0f s", cancel_wait_s)
        error = None if unwinding or task.cancelled() else task.exception()
        if isinstance(error, LoopStopped):
            reason, batch = error.reason, error.batch
        elif error is None and task.done() and not task.cancelled():
            return "completed"
        elif due_at is None:
            raise error or asyncio.CancelledError()  # failed on its own: the supervisor restarts it
        else:
            if error is not None:
                logger.error("the training loop failed while stopping: %r", error)
            reason, batch = stop.reason() or "cancel", _resume_batch(spec.log_path)
        logger.info("stopping %s: %s", spec.task_id, reason)
        if capture.training_client is None:
            raise FinalSaveFailed("no training client to save from")
        try:
            await asyncio.wait_for(checkpoint_utils.save_checkpoint_async(
                capture.training_client, name="final", log_path=spec.log_path, kind="both", ttl_seconds=None,
                loop_state={"batch": batch, "final": True, "stop_reason": reason}), timeout=save_timeout_s)
        except Exception as error:
            raise FinalSaveFailed(f"the final save failed: {error!r}") from error
        return reason


def _unmute_after_bittensor() -> None:
    """Import bittensor now, not mid-run: its import sets every logger that exists then to CRITICAL, which silenced
    this module (the loop's own failure among them) and the episodes' errors. Then give them back."""
    try:
        import bittensor  # noqa: F401
    except ImportError:
        pass
    from reliquary.shared.log_levels import unmute_reliquary_loggers

    unmute_reliquary_loggers()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m reliquary.lora_rl.loop")
    parser.add_argument("--spec", required=True, type=Path)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    _unmute_after_bittensor()
    faulthandler.enable(all_threads=True)    # a native crash leaves its stacks in the log
    try:
        from reliquary.eval.operator import AdminClient

        spec, admin_url, admin_secret = read_spec_file(args.spec)
        api_key = os.environ.get("TINKER_API_KEY", "")
        if not api_key:
            raise RuntimeError("TINKER_API_KEY (the loop key) is not set")
        reason = asyncio.run(run_loop(spec, api_key=api_key, poll=admin_poll(AdminClient(admin_url, admin_secret),
                                                                             spec.task_id)))
    except FinalSaveFailed:
        logger.exception("the final save failed")
        return EXIT_SAVE_FAILED
    except Exception:  # noqa: BLE001 - the supervisor reads the exit code
        logger.exception("the loop failed")
        return 1
    except BaseException as exc:            # a cancellation or an exit raised in the loop: named, then let through
        logger.exception("the loop ended on %s", type(exc).__name__)
        raise
    logger.info("loop of %s ended: %s", spec.task_id, reason)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
