"""A managed LoRA RL order's loop: the cookbook's RL loop on the order's gateway, stopped by the order.

The supervisor (``reliquary rl lora-loops``) writes ``<state>/<task>/spec.json`` and runs, with the loop key in
``TINKER_API_KEY``::

    python -m reliquary.lora_rl.loop --spec <state>/<task>/spec.json

The loop stops at a customer cancel, a market stop, the deadline less the final-save margin, or the token budget
less one batch; it then saves ``final`` (state and sampler weights). A restarted process resumes from the last
record of ``<log_path>/checkpoints.jsonl`` (the cookbook's own resume). Exit codes: 0 after the final save, 3 if
the final save failed, 1 on any other error.
"""
from __future__ import annotations

import argparse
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

from reliquary.lora_rl.registry_rl import build_classes, coalesce_cookbook_sampling

logger = logging.getLogger(__name__)

# Seconds before the deadline at which the loop stops, so that the final save lands before the market stops.
FINAL_SAVE_MARGIN_S = 900.0
RECIPE_NAME = "reliquary_lora_rl"
# The dataset's length: the run ends on a stop, not on running out of batches.
MAX_BATCHES = 1_000_000
EXIT_SAVE_FAILED = 3
# Once a stop is due, how long the loop waits for the step in flight to end before cancelling it, and how long the
# final save may take: together within FINAL_SAVE_MARGIN_S.
STEP_GRACE_S = 600.0
SAVE_TIMEOUT_S = 240.0
CLOSE_TIMEOUT_S = 30.0


class FinalSaveFailed(RuntimeError):
    """The loop stopped but its ``final`` save could not be made."""


class LoopStopped(Exception):
    """Raised by the dataset's gate before batch ``batch`` is drawn: the run ends between two steps."""

    def __init__(self, reason: str, batch: int) -> None:
        super().__init__(f"{reason} before batch {batch}")
        self.reason, self.batch = reason, batch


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
    save_every: int = 10

    @classmethod
    def from_admin(cls, row: Mapping[str, Any], *, log_root: Path) -> LoopSpec:
        """From a ``GET /admin/v1/training/lora`` row."""
        lora, training = row["lora"], row["lora"]["training"]
        return cls(task_id=row["task_id"], base_url=lora["gateway_url"], model=row["model"],
                   renderer=lora["renderer"],
                   environments=tuple((e["name"], int(e["share_bps"]), int(e["max_new_tokens"]))
                                      for e in lora["environments"]),
                   group_size=int(training["group_size"]), groups_per_batch=int(training["groups_per_batch"]),
                   learning_rate=float(training["learning_rate"]), lora_rank=int(training["lora_rank"]),
                   max_completion_tokens=int(training["max_completion_tokens"]),
                   temperature=float(training["temperature"]),
                   max_tokens=None if row.get("max_tokens") is None else int(row["max_tokens"]),
                   deadline_at=float(row["deadline_at"]), account=row.get("account"),
                   log_path=str(Path(log_root) / row["task_id"]))

    def to_dict(self) -> dict[str, Any]:
        out = dataclasses.asdict(self)
        out["environments"] = [list(e) for e in self.environments]
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LoopSpec:
        return cls(**{**data, "environments": tuple((str(n), int(b), int(m)) for n, b, m in data["environments"])})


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
                market_stopped: bool) -> str | None:
    """Why the loop stops now, or None. The token stop keeps one batch's worth of completion tokens in hand."""
    if stop_requested:
        return "cancel"
    if market_stopped:
        return "market_stopped"
    if now >= spec.deadline_at - FINAL_SAVE_MARGIN_S:
        return "deadline"
    batch = spec.groups_per_batch * spec.group_size * spec.max_completion_tokens
    if spec.max_tokens is not None and tokens_used >= spec.max_tokens - batch:
        return "max_tokens"
    return None


def admin_poll(admin, task_id: str) -> Callable[[], Awaitable[dict]]:
    """``GET /admin/v1/training/lora/{task_id}/loop-poll``, off the event loop."""
    path = f"/admin/v1/training/lora/{task_id}/loop-poll"

    async def poll() -> dict:
        return await asyncio.to_thread(admin.json, "GET", path)

    return poll


def cookbook_config(spec: LoopSpec, *, gate: Callable[[int], None] | None = None):
    """The cookbook's ``rl.train.Config`` for ``spec``: the mix as ``name:share_bps``, each env's length. ``gate``
    runs before each batch is drawn (on this config's own dataset class)."""
    from tinker_cookbook.rl.train import Config

    _, _, Dataset, Builder = build_classes()
    if gate is not None:
        Dataset.gate = staticmethod(gate)
    mix = ",".join(f"{name}:{bps}" for name, bps, _ in spec.environments)
    lengths = json.dumps({name: length for name, _, length in spec.environments}, sort_keys=True)
    builder = Builder(envs=mix, lengths=lengths, account=spec.account, groups_per_batch=spec.groups_per_batch,
                      group_size=spec.group_size, model_name_for_tokenizer=spec.model, renderer_name=spec.renderer,
                      n_batches=MAX_BATCHES, seed=spec.seed)
    return Config(learning_rate=spec.learning_rate, dataset_builder=builder, model_name=spec.model,
                  recipe_name=RECIPE_NAME, renderer_name=spec.renderer, lora_rank=spec.lora_rank,
                  max_tokens=spec.max_completion_tokens, temperature=spec.temperature, log_path=spec.log_path,
                  base_url=spec.base_url, eval_every=0, save_every=spec.save_every)


_MISSING = object()


class _ClientCapture:
    """While active, keeps the training client the cookbook creates (fresh or resumed) and, once stopping,
    holds back the service client's close (the cancel unwinds the cookbook's ``with``) until the final save."""

    WRAPPED = ("create_lora_training_client", "create_training_client_from_state_with_optimizer")

    def __init__(self, service_class) -> None:
        self.service_class = service_class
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

    def __init__(self, spec: LoopSpec, local: Callable[[], int], *, base: int = 0) -> None:
        self.spec, self.local, self.base = spec, local, base
        self.polled: Mapping[str, Any] = {}
        self.on_stop: Callable[[], None] = lambda: None

    def tokens_used(self) -> int:
        return max(self.base + self.local(), int(self.polled.get("tokens_used") or 0))

    def reason(self) -> str | None:
        return stop_reason(self.spec, now=time.time(), tokens_used=self.tokens_used(),
                           stop_requested=bool(self.polled.get("stop_requested")),
                           market_stopped=bool(self.polled.get("market_stopped")))

    def gate(self, batch: int) -> None:
        reason = self.reason()
        if reason is not None:
            self.on_stop()
            raise LoopStopped(reason, batch)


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
            if isinstance(row, dict) and "progress/batch" in row:
                last = int(row["progress/batch"])
    return 0 if last is None else last + 1


async def run_loop(spec: LoopSpec, *, api_key: str, poll: Callable[[], Awaitable[Mapping[str, Any]]],
                   every_s: float = 15.0, step_grace_s: float = STEP_GRACE_S,
                   save_timeout_s: float = SAVE_TIMEOUT_S) -> str:
    """Train until a stop (then save ``final`` and return its reason) or until the cookbook ends (``"completed"``:
    the cookbook made its own final save). ``FinalSaveFailed`` when the stop's save fails or times out.

    A stop ends the run between two steps: the dataset's gate raises ``LoopStopped`` before the next batch is drawn,
    so no training request is cut in half (a request cancelled while it is submitted leaves the client's request
    order with a gap that every later request, the save included, waits on). Only when the step in flight has not
    ended ``step_grace_s`` after the stop is due is it cancelled; the save is bounded by ``save_timeout_s``."""
    import tinker
    from tinker_cookbook import checkpoint_utils
    from tinker_cookbook.rl import train

    os.environ["TINKER_API_KEY"] = api_key
    Path(spec.log_path).mkdir(parents=True, exist_ok=True)
    coalescer = coalesce_cookbook_sampling()    # one sample job per group, not per sequence; counts what it sampled
    stop = _StopState(spec, lambda: coalescer.sampled_tokens, base=_resumed_sampled_tokens(spec.log_path))
    config = cookbook_config(spec, gate=stop.gate)
    with _ClientCapture(tinker.ServiceClient) as capture:
        stop.on_stop = lambda: setattr(capture, "stopping", True)
        task = asyncio.create_task(train.main(config))
        due_at = None
        try:
            while True:
                done, _ = await asyncio.wait({task}, timeout=every_s)
                if done:
                    break
                try:
                    stop.polled = await asyncio.wait_for(poll(), timeout=max(every_s * 4, 60.0))
                except Exception as error:  # noqa: BLE001 - an admin blip does not end the run; the rest still does
                    logger.warning("loop poll failed (%s)", error)
                if due_at is None and stop.reason() is not None:
                    due_at = time.monotonic()
                    logger.info("stop due for %s (%s): ending after the step in flight", spec.task_id, stop.reason())
                if due_at is not None and time.monotonic() - due_at >= step_grace_s:
                    logger.warning("the step in flight did not end within %.0f s: cancelling it", step_grace_s)
                    capture.stopping = True
                    task.cancel()
                    await asyncio.wait({task}, timeout=save_timeout_s)
                    break
        finally:
            if not task.done():
                task.cancel()
        error = None if task.cancelled() else task.exception()
        if isinstance(error, LoopStopped):
            reason, batch = error.reason, error.batch
        elif error is None and not task.cancelled():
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m reliquary.lora_rl.loop")
    parser.add_argument("--spec", required=True, type=Path)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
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
    logger.info("loop of %s ended: %s", spec.task_id, reason)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
