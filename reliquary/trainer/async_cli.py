"""Runtime wiring for ``reliquary train-async``: the detached async trainer (rl-async-design.md §4.7-4.8).

Same topology as ``train-worker``: its own GPU box, a single card or torchrun FSDP2 ranks
(``RELIQUARY_TRAINER_BACKEND=fsdp2``: rank 0 drives, the others follow ``LOAD`` / ``TRAIN`` / ``GATHER``). The
buffer, the submissions, the lease book and the prices are the validator's, reached through the trainer link
(``TrainerLink``, ``RELIQUARY_RL_TRAINER_URL`` + ``RELIQUARY_RL_TRAINER_TOKEN``); the target mix and the checkpoint
run come from the validator's task (``/rl/trainer/config``).

Start: a fresh lease book (no checkpoint adopted) starts from the base model (``DEFAULT_BASE_MODEL``, or
``RELIQUARY_RL_BASE_MODEL``, at ``RELIQUARY_RL_BASE_MODEL_REVISION`` when set), published and adopted as checkpoint 0. Otherwise the trainer resumes from the weights
of the latest published checkpoint, rebuilt from the bucket through the validator's signed index (``GET
/rl/trainer/checkpoint``, ``CheckpointSync``); a version published but never adopted (a crash between the two) is adopted
first. The optimizer starts fresh (the bf16 checkpoint is all the bucket holds).

Publication: ``DeltaPublisher`` into ``reliquary-public`` (``R2_PUBLIC_*``), the anchors carrying the model's config
and tokenizer; Hugging Face backups every ``RELIQUARY_RL_HF_BACKUP_EVERY`` steps under
``ReliquaryForge/<RELIQUARY_RL_HF_BACKUP_PREFIX>-step-<n>`` (``keep_last``, milestones), off the training path.
"""
from __future__ import annotations

import json
import logging
import math
import os
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Mapping

logger = logging.getLogger(__name__)

HF_BACKUP_NAMESPACE = "ReliquaryForge"


def _eos_ids(model_path, load_kwargs) -> tuple[int, ...]:
    """The model's stop tokens, as the validator's grader resolves them (``rl_async_service._grader_for``)."""
    from types import SimpleNamespace

    from transformers import AutoConfig, GenerationConfig

    from reliquary.shared.modeling import load_tokenizer, resolve_eos_token_ids

    try:
        generation = GenerationConfig.from_pretrained(model_path, **load_kwargs)
    except OSError:
        generation = None
    model = SimpleNamespace(config=AutoConfig.from_pretrained(model_path, **load_kwargs), generation_config=generation)
    return tuple(sorted(resolve_eos_token_ids(model, load_tokenizer(model_path, **load_kwargs))))


def _download_base_model(settings: Mapping[str, Any]) -> str:
    """The base model's local path; a pinned ``base_model_revision`` wins over the default model's revision.

    Everything after the download (EOS ids, FSDP2 load, Miles conversion) reads this local snapshot."""
    from huggingface_hub import snapshot_download

    from reliquary.constants import DEFAULT_BASE_MODEL, DEFAULT_BASE_MODEL_REVISION

    base = settings["base_model"] or DEFAULT_BASE_MODEL
    revision = settings.get("base_model_revision") or (None if settings["base_model"] else DEFAULT_BASE_MODEL_REVISION)
    if Path(base).is_dir():
        return base
    return snapshot_download(base, **({"revision": revision} if revision else {}))


def _heartbeat_s(env: Mapping[str, str]) -> float:
    value = float(env.get("RELIQUARY_RL_TRAINER_HEARTBEAT_S", "60"))
    if not 5 <= value <= 300:                   # well under the validator's outage grace (600 s)
        raise ValueError("RELIQUARY_RL_TRAINER_HEARTBEAT_S must be in [5, 300]")
    return value


def _int(env: Mapping[str, str], name: str, default: int | None, *, minimum: int = 1) -> int | None:
    raw = str(env.get(name, "")).strip()
    if not raw:
        return default
    value = int(raw, 10)
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def _seconds(env: Mapping[str, str], name: str, default: float | None) -> float | None:
    raw = str(env.get(name, "")).strip()
    if not raw:
        return default
    value = float(raw)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return value


def async_trainer_settings(env: Mapping[str, str] = os.environ) -> dict[str, Any]:
    """Everything the entry reads from the environment, checked before any GPU work."""
    url = str(env.get("RELIQUARY_RL_TRAINER_URL", "")).strip()
    token = str(env.get("RELIQUARY_RL_TRAINER_TOKEN", "")).strip()
    hotkey = str(env.get("RELIQUARY_RL_VALIDATOR_HOTKEY", "")).strip()
    if not (url and token and hotkey):
        raise ValueError("RELIQUARY_RL_TRAINER_URL, RELIQUARY_RL_TRAINER_TOKEN and RELIQUARY_RL_VALIDATOR_HOTKEY "
                         "are required")
    prefix = str(env.get("RELIQUARY_RL_HF_BACKUP_PREFIX", "")).strip()
    every = _int(env, "RELIQUARY_RL_HF_BACKUP_EVERY", None)
    if bool(prefix) != bool(every):
        raise ValueError("RELIQUARY_RL_HF_BACKUP_PREFIX and RELIQUARY_RL_HF_BACKUP_EVERY go together")
    return {
        "url": url, "token": token, "validator_hotkey": hotkey, "link_prefix": _link_prefix(env),
        "state_dir": Path(env.get("RELIQUARY_TRAINER_STATE_DIR", "/root/reliquary/trainer")) / "async",
        "base_model": str(env.get("RELIQUARY_RL_BASE_MODEL", "")).strip() or None,
        "base_model_revision": str(env.get("RELIQUARY_RL_BASE_MODEL_REVISION", "")).strip() or None,
        "batch_groups": _int(env, "RELIQUARY_RL_BATCH_GROUPS", 512),
        "steps_per_checkpoint": _int(env, "RELIQUARY_RL_STEPS_PER_CHECKPOINT", 1),
        "anchor_interval": _int(env, "RELIQUARY_RL_ANCHOR_INTERVAL", 50),
        "hf_prefix": prefix or None, "hf_every": every,
        "hf_keep_last": _int(env, "RELIQUARY_RL_HF_BACKUP_KEEP", 3),
        "hf_milestone_every": _int(env, "RELIQUARY_RL_HF_BACKUP_MILESTONE_EVERY", None),
        # the out-of-zone audits on this trainer's weights (the validator's default audit source)
        "audits": str(env.get("RELIQUARY_RL_TRAINER_AUDITS", "1")).strip() != "0",
        "audits_per_step": _int(env, "RELIQUARY_RL_TRAINER_AUDITS_PER_STEP", 128),
        # the round before each step: max(_AUDIT_MIN_S, _AUDIT_SHARE x the last step's train seconds), or a fixed
        # _AUDIT_BUDGET_S when set (``AsyncTrainer.audit_budget``)
        "audit_budget_s": _seconds(env, "RELIQUARY_RL_TRAINER_AUDIT_BUDGET_S", None),
        "audit_min_s": _seconds(env, "RELIQUARY_RL_TRAINER_AUDIT_MIN_S", 60.0),
        "audit_share": _seconds(env, "RELIQUARY_RL_TRAINER_AUDIT_SHARE", 0.25),
        # rollouts per batched audit forward (the Miles gateway judges several groups per call)
        "audit_rollouts_per_call": _int(env, "RELIQUARY_RL_TRAINER_AUDIT_ROLLOUTS_PER_CALL", 64),
        # lab replay: each batch pickled to <dir>/step-<version>.pkl before it trains (off when unset)
        "dump_dir": Path(str(env["RELIQUARY_RL_TRAINER_DUMP_DIR"]).strip())
        if str(env.get("RELIQUARY_RL_TRAINER_DUMP_DIR", "")).strip() else None,
        "dump_keep": _int(env, "RELIQUARY_RL_TRAINER_DUMP_KEEP", 4),
        # the next batch is downloaded while this one trains; the step's reports go out in parallel
        "prefetch": str(env.get("RELIQUARY_RL_TRAINER_PREFETCH", "1")).strip() != "0",
        "report_workers": _int(env, "RELIQUARY_RL_TRAINER_REPORT_WORKERS", 16),
        # liveness for the validator's outage pay: always on (a silent trainer reads as down)
        "heartbeat_s": _heartbeat_s(env),
    }


def managed_runtime_identity(env: Mapping[str, str], task: Mapping[str, Any]) -> dict[str, str] | None:
    """An unmanaged trainer keeps its old protocol; a supervisor runtime requires every pin."""
    if not (env.get("RELIQUARY_RL_RUNTIME_ID") or env.get("RELIQUARY_RL_ORDER_SHA256")):
        return None
    identity = {key: str(env.get(name, "")).strip() for key, name in (
        ("task_id", "RELIQUARY_TASK_ID"), ("order_sha256", "RELIQUARY_RL_ORDER_SHA256"),
        ("run_id", "RELIQUARY_RL_RUN"), ("runtime_id", "RELIQUARY_RL_RUNTIME_ID"))}
    if not all(identity.values()) or task.get("task_id") != identity["task_id"] or task.get("run") != identity["run_id"]:
        raise ValueError("managed trainer task/run identity does not match its supervisor")
    return identity


def run_trainer_lifecycle(trainer, heartbeat, *, runtime=None, backup=None) -> None:
    """A quiesced acknowledgement is sent only after all local workers have joined successfully."""
    try:
        if runtime is not None:
            runtime.ready(trainer.version)
        result = run_forever(trainer)
        if runtime is not None:
            if result != "draining":
                raise RuntimeError("managed trainer stopped without a drain request")
            trainer.quiesce()
    finally:
        try:
            heartbeat.stop()
        finally:
            try:
                trainer.close()
            finally:
                if backup is not None:
                    backup.close(timeout=60)
    if runtime is not None:
        runtime.quiesced(trainer.version)


EXECUTOR_ID_ENV = "RELIQUARY_RL_TRAINER_EXECUTOR_ID"


def _link_prefix(env: Mapping[str, str]) -> str:
    """A rented pod (an executor id) reaches its task's trainer routes through the front (``/rl/<task>/trainer``,
    ``RELIQUARY_TASK_ID``); an operator's trainer, the controller's own listener (``/rl/trainer``)."""
    task = str(env.get("RELIQUARY_TASK_ID", "")).strip()
    if not (str(env.get(EXECUTOR_ID_ENV, "")).strip() and task):
        return "/rl/trainer"
    from reliquary.miner.rl_task_choice import task_prefix

    return f"{task_prefix(task)}/trainer"


def trainer_link(settings: Mapping[str, Any], *, client=None):
    from reliquary.trainer.rl_link import TrainerLink

    return TrainerLink(settings["url"], settings["token"], client=client, prefix=settings["link_prefix"])


def checkpoint_store(link, env: Mapping[str, str] = os.environ):
    """The publisher's store: presigned uploads through the link on a rented pod (an executor id and no
    ``R2_PUBLIC_*`` key), else the bucket directly with the operator's keys."""
    from reliquary.trainer.ckpt_publisher import R2ObjectStore

    keyed = any(str(env.get(f"R2_PUBLIC_{n}", "")).strip() for n in ("ACCESS_KEY_ID", "SECRET_ACCESS_KEY"))
    if str(env.get(EXECUTOR_ID_ENV, "")).strip() and not keyed:
        from reliquary.trainer.presigned_store import PresignedObjectStore

        return PresignedObjectStore(link)
    from reliquary.infrastructure.storage import public_checkpoint_bucket, public_checkpoint_client

    return R2ObjectStore(public_checkpoint_client(), public_checkpoint_bucket())


def publisher_options(store) -> dict[str, int]:
    """Extra ``DeltaPublisher`` arguments a store asks for (the presigned one: smaller anchor shards)."""
    size = getattr(store, "anchor_shard_bytes", None)
    return {} if size is None else {"anchor_shard_bytes": int(size)}


def drop_hf_backup_on_pod(store, settings: dict) -> None:
    """A pod on presigned uploads holds no bucket or hub credential: the HF backup is off there."""
    if getattr(store, "anchor_shard_bytes", None) is not None and settings["hf_prefix"]:
        logger.warning("presigned checkpoint store: the Hugging Face backup is off on this pod")
        settings["hf_prefix"] = settings["hf_every"] = None


def resume_weights(link, *, validator_hotkey: str, work_dir: Path, sync=None, fetch=None):
    """``(state, version, model_files_dir)`` of the latest published checkpoint, or None on a fresh book. A published
    version ahead of the book (published, then the trainer died before adopting it) is adopted here."""
    latest = link.latest_checkpoint
    if latest is None:
        return None
    if fetch is None:
        fetch = link.checkpoint
    if sync is None:
        from reliquary.miner.ckpt_sync import CheckpointSync

        sync = CheckpointSync(validator_hotkey=validator_hotkey, work_dir=work_dir / "download",
                              model_dir=work_dir / "model-files")
    state, version, _ = sync.sync(fetch(), None, None)
    if version < latest:
        raise RuntimeError(f"the bucket's latest checkpoint {version} is behind the adopted {latest}")
    if version > latest:
        logger.warning("checkpoint %d was published but not adopted; adopting it", version)
        link.adopt_checkpoint(version)
    return state, version, sync.model_dir


PROFILE_ADOPTED_ENV = "RELIQUARY_RL_TRAINER_PROFILE_ADOPTED"


def _restart(env: dict) -> None:
    """This process again, under ``env``: the same interpreter flags and command (``sys.orig_argv``: ``-m`` and
    ``-u`` kept, as ``cli/main.py`` restarts under a served contract); buffered output flushed first."""
    import sys

    sys.stdout.flush()
    sys.stderr.flush()
    os.execve(sys.executable, [sys.executable, *sys.orig_argv[1:]], env)


def _check_controller_profile(profile_id: str, contract) -> None:
    """SystemExit unless this trainer can run what the controller sends: a profile of its catalogue, or a contract
    that parses under that id (checked here, so the error names the controller rather than an import traceback)."""
    from reliquary.protocol.profiles import PROFILES, profile_from_contract

    if contract is None:
        if profile_id not in PROFILES:
            raise SystemExit(f"the controller runs the protocol profile {profile_id!r}, unknown to this trainer's "
                             f"reliquary (another version?)")
        return
    try:
        carried = profile_from_contract(contract).profile_id
    except (ValueError, TypeError, KeyError) as exc:
        raise SystemExit(f"the controller's task contract does not parse here: {exc}") from exc
    if carried != profile_id:
        raise SystemExit(f"the controller's task contract is profile {carried!r}, it announces {profile_id!r}")


def adopt_task_profile(task: Mapping[str, Any], environ: Mapping[str, str], *, active: str, state_dir: Path,
                       reexec=_restart) -> None:
    """Run the protocol profile the controller runs (``task["profile"]``, ``/rl/trainer/config``).

    A rented trainer pod is started with no ``RELIQUARY_PROTOCOL_PROFILE`` (the platform sends the order's model
    only), and the profile is read at import: this process would train, judge and audit under the default profile.
    Without either profile variable, the controller's profile (or its carried contract, written under
    ``state_dir``) is set and the process starts again (``reexec(env)``, before any model work; ``reexec=None``:
    torchrun ranks cannot restart alone, so it is refused). With one set, it must name the controller's profile.
    An older controller that sends no profile leaves the local one (a warning)."""
    from reliquary.protocol.profiles import TASK_CONTRACT_ENV_VAR

    wanted = task.get("profile")
    if not isinstance(wanted, Mapping) or not wanted.get("profile_id"):
        logger.warning("the controller sends no protocol profile: running %s", active)
        return
    profile_id, contract = str(wanted["profile_id"]), wanted.get("contract")
    explicit = any(str(environ.get(n, "")).strip() for n in ("RELIQUARY_PROTOCOL_PROFILE", TASK_CONTRACT_ENV_VAR))
    if active == profile_id and (explicit or contract is None):
        return
    if explicit or str(environ.get(PROFILE_ADOPTED_ENV, "")).strip():
        raise SystemExit(f"this trainer runs the protocol profile {active!r}, its controller {profile_id!r}: "
                         f"set RELIQUARY_PROTOCOL_PROFILE / RELIQUARY_TASK_CONTRACT to the controller's")
    if reexec is None:
        raise SystemExit(f"set RELIQUARY_PROTOCOL_PROFILE={profile_id} (or the task contract) on every rank: "
                         f"the controller runs it, this trainer runs {active!r}")
    _check_controller_profile(profile_id, contract)
    env = {k: v for k, v in environ.items() if k not in ("RELIQUARY_PROTOCOL_PROFILE", TASK_CONTRACT_ENV_VAR)}
    env[PROFILE_ADOPTED_ENV] = "1"
    if contract is not None:
        path = Path(state_dir) / "task-contract.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(contract, sort_keys=True))
        env[TASK_CONTRACT_ENV_VAR] = str(path)
    else:
        env["RELIQUARY_PROTOCOL_PROFILE"] = profile_id
    logger.warning("adopting the controller's protocol profile %s (was %s): restarting", profile_id, active)
    reexec(env)


def settle_logging() -> list[str]:
    """Import bittensor now, then give back the Reliquary loggers it muted; returns their names.

    bittensor's import sets every logger that already exists to CRITICAL (``shared.log_levels``). The trainer's
    modules are imported before the checkpoint sync first imports bittensor, so without this its INFO lines
    (``groups reported``, ``checkpoint published``) never reach the log. Importing it first makes the mute
    happen once, here, where it is undone."""
    try:
        import bittensor  # noqa: F401  (imported for its side effect on logging)
    except ImportError:
        pass
    from reliquary.shared.log_levels import unmute_reliquary_loggers

    return unmute_reliquary_loggers()


def disable_cudnn_attention(torch) -> None:
    """The trainer's sdpa never takes the cuDNN backend: its fused attention graph fails on long sequences
    (``mha_graph.execute``) and kills the rank. Flash and memory-efficient kernels serve the same calls."""
    torch.backends.cuda.enable_cudnn_sdp(False)


def run_async_train_worker() -> None:
    settle_logging()                            # before any reliquary module logs (bittensor mutes them)
    import torch

    disable_cudnn_attention(torch)              # every rank, before any model is built

    from reliquary.constants import ATTN_IMPLEMENTATION, DEFAULT_BASE_MODEL
    from reliquary.miner.rl_async import write_hf_dir
    from reliquary.shared.modeling import load_text_generation_model
    from reliquary.trainer.async_trainer import AsyncTrainer, AsyncTrainerConfig
    from reliquary.trainer.ckpt_publisher import DeltaPublisher
    from reliquary.trainer.cli import _check_trainer_launch, _run_train_follower
    from reliquary.trainer.distributed import (
        CommandChannel, broadcasting_train_step, gather_full_state_dict, init_distributed, load_sharded_model,
        trainer_backend,
    )
    from reliquary.trainer.rl_link import TrainerLink, TrainerRuntime
    from reliquary.validator import telemetry
    from reliquary.validator.training import configure_distributed, reset_training_state, train_step

    dist_ctx = channel = gateway = link = None
    backend = trainer_backend()
    managed = bool(os.environ.get("RELIQUARY_RL_RUNTIME_ID") or os.environ.get("RELIQUARY_RL_ORDER_SHA256"))
    if managed and os.environ.get(EXECUTOR_ID_ENV):
        raise ValueError("a managed local trainer cannot also be a pod executor")
    if managed and backend != "single":
        raise ValueError("managed trainer requires the single backend")
    _check_trainer_launch(backend, os.environ)
    if backend == "fsdp2":
        from reliquary.constants import KL_BETA

        if float(KL_BETA) != 0.0:
            raise SystemExit("fsdp2 trainer requires KL_BETA == 0")
        dist_ctx = init_distributed()
        channel = CommandChannel(dist_ctx)
        configure_distributed(dist_ctx)
        if not dist_ctx.is_main:
            _run_train_follower(dist_ctx, channel)
            return

    heartbeat = None
    try:
        from reliquary.trainer.rl_link import TrainerHeartbeat

        settings = async_trainer_settings()
        if managed:
            link = TrainerLink(settings["url"], settings["token"], timeout_s=10.0)
        else:
            link = trainer_link(settings)
            # An executor may take longer than its staleness window to load the model.
            heartbeat = TrainerHeartbeat(link, settings["heartbeat_s"]).start()
        from reliquary.protocol.profiles import ACTIVE_PROTOCOL_PROFILE

        task = link.config()
        identity = managed_runtime_identity(os.environ, task)
        runtime = None if identity is None else TrainerRuntime(link, identity)
        if runtime is not None:
            pinned_profile = os.environ.get("RELIQUARY_PROTOCOL_PROFILE")
            if (pinned_profile != ACTIVE_PROTOCOL_PROFILE.profile_id
                    or task.get("profile") != {"profile_id": pinned_profile, "contract": None}):
                raise ValueError("managed trainer requires its supervisor's pinned catalogue profile")
            if settings["hf_prefix"]:
                raise ValueError("managed trainer requires the single backend without background HF backups")
            snapshot = runtime.snapshot()          # identity and freshness before model download or GPU work
            if not snapshot["controller_ready"] or snapshot["drain_requested"] or snapshot["trainer_quiesced"]:
                raise ValueError("managed controller is not available for trainer startup")
            if not settings["base_model"] or not Path(settings["base_model"]).is_dir():
                raise ValueError("managed trainer requires its verified local base model")
            heartbeat = TrainerHeartbeat(link, settings["heartbeat_s"]).start()
        else:
            adopt_task_profile(task, os.environ, active=ACTIVE_PROTOCOL_PROFILE.profile_id,
                               state_dir=settings["state_dir"], reexec=_restart if dist_ctx is None else None)
        telemetry.init(settings["validator_hotkey"], {
            "task_id": task["task_id"], "run": task["run"], "targets": task["targets"], "backend": backend,
            "order_id": task.get("order_id"), "wandb": task.get("wandb"),
            "batch_groups": settings["batch_groups"], "steps_per_checkpoint": settings["steps_per_checkpoint"],
            "gpus": dist_ctx.world_size if dist_ctx is not None else 1}, role="trainer", version=str(task["run"]))
        state_dir: Path = settings["state_dir"]
        state_dir.mkdir(parents=True, exist_ok=True)
        resumed = resume_weights(link, validator_hotkey=settings["validator_hotkey"], work_dir=state_dir / "resume")
        if resumed is None:
            base = settings["base_model"] or DEFAULT_BASE_MODEL
            model_path = _download_base_model(settings)
            model_dir, version = Path(model_path), None
            logger.info("fresh lease book: starting from %s", base)
        else:
            state, version, model_dir = resumed
            model_path = str(write_hf_dir(state, model_dir, state_dir / "resume" / "model"))
            del state
            logger.info("resuming from checkpoint %d", version)
        settle_logging()                        # cheap insurance: a later bittensor logging reset would mute us again
        load_kwargs = {}
        eos_ids = _eos_ids(model_path, load_kwargs)

        started = time.monotonic()
        live: dict = {}                         # the trainer, once built (train_step may hand back a new model)

        def current():
            return live["trainer"].model if "trainer" in live else model

        if backend == "miles":
            gateway, model, step_fn, state_fn, miles_audit = _start_miles(model_path, version, eos_ids)
        elif dist_ctx is None:
            model = load_text_generation_model(model_path, torch_dtype=torch.bfloat16,
                                               attn_implementation=ATTN_IMPLEMENTATION).to("cuda:0")
            try:
                model.gradient_checkpointing_enable()
            except (AttributeError, NotImplementedError):
                logger.warning("model does not support gradient checkpointing")
            state_fn = lambda: current().state_dict()  # noqa: E731
            step_fn = train_step
        else:
            channel.send("LOAD", {"model_path": model_path, "load_kwargs": load_kwargs})
            model = load_sharded_model(model_path, load_kwargs, dist_ctx, attn_implementation=ATTN_IMPLEMENTATION)

            def state_fn():
                channel.send("GATHER")
                return gather_full_state_dict(current(), dist_ctx)

            step_fn = broadcasting_train_step(channel, train_step)
        audits = None
        if settings["audits"]:
            from reliquary.trainer.audits import TrainerAudits, audit_group, broadcasting_audit

            if backend == "miles":
                audit_fn = miles_audit
            else:
                audit_fn = audit_group if dist_ctx is None else broadcasting_audit(channel)
            audits = TrainerAudits(link, audit_fn=audit_fn,
                                   max_rollouts_per_call=settings.get("audit_rollouts_per_call", 64))
        logger.info("startup_stage=trainer_model_load elapsed_seconds=%.3f", time.monotonic() - started)
        reset_training_state()

        store = checkpoint_store(link)
        drop_hf_backup_on_pod(store, settings)
        publisher = DeltaPublisher(run=str(task["run"]), **publisher_options(store),
                                   store=store,
                                   staging_dir=state_dir / "staging", anchor_interval=settings["anchor_interval"],
                                   model_dir=model_dir)
        backup = None
        if settings["hf_prefix"]:
            from reliquary.trainer.hf_backup import BackgroundHfBackup, HfRepoPerBackup

            repos = HfRepoPerBackup(HF_BACKUP_NAMESPACE, settings["hf_prefix"],
                                   receipt_dir=state_dir / "hf-publications")
            backup = BackgroundHfBackup(upload=repos.upload, list_backups=repos.list_backups,
                                        delete_backup=repos.delete_backup, keep_last=settings["hf_keep_last"],
                                        milestone_every=settings["hf_milestone_every"],
                                        staging_dir=state_dir / "hf-staging")
        config = AsyncTrainerConfig(batch_groups=settings["batch_groups"],
                                    steps_per_checkpoint=settings["steps_per_checkpoint"],
                                    hf_backup_every=settings["hf_every"],
                                    eos_ids=eos_ids,
                                    audits_per_step=settings["audits_per_step"],
                                    audit_budget_s=settings["audit_budget_s"],
                                    audit_min_s=settings.get("audit_min_s", 60.0),
                                    audit_share=settings.get("audit_share", 0.25),
                                    dump_dir=settings.get("dump_dir"), dump_keep=settings.get("dump_keep", 4),
                                    prefetch=settings["prefetch"], report_workers=settings["report_workers"])
        link.requeue()                          # this trainer holds nothing yet

        def backup_save(state, folder, *, lr_schedule_step):
            from reliquary.trainer.hf_backup import write_backup_profile

            write_hf_dir(state, model_dir, folder)
            write_backup_profile(folder, lr_schedule_step=lr_schedule_step,
                                 checkpoint_run=str(task["run"]), task_id=str(task["task_id"]))

        trainer = AsyncTrainer(
            model, config=config, buffer=link, submissions=link, book=link, publisher=publisher,
            state_fn=state_fn, backup=backup, backup_save=backup_save,
            train_step_fn=step_fn, audits=audits, final_checkpoint=task.get("max_steps"),
            global_step_hint=None if version is None else version * settings["steps_per_checkpoint"],
            drain_requested=None if runtime is None else runtime.drain_requested)
        live["trainer"] = trainer
        logger.info("train-async starting: task %s, run %s, target mix %s (priced, not enforced), checkpoint %d",
                    task["task_id"], task["run"], task["targets"], trainer.version)
        try:
            lifecycle_heartbeat, heartbeat = heartbeat, None
            run_trainer_lifecycle(trainer, lifecycle_heartbeat, runtime=runtime, backup=backup)
        finally:
            telemetry.finish()
    finally:
        # An early heartbeat join can fail. Followers and the gateway still need to stop on every exit.
        with ExitStack() as cleanup:
            if link is not None and hasattr(link, "close"):
                cleanup.callback(link.close)
            if gateway is not None:
                cleanup.callback(gateway.stop)
            if channel is not None:
                cleanup.callback(channel.send, "STOP")
            if heartbeat is not None:
                cleanup.callback(heartbeat.stop)


def _start_miles(model_path, version: int | None, eos_ids):
    """``RELIQUARY_TRAINER_BACKEND=miles``: the gateway started on this box's GPUs from ``model_path``, then the
    trainer's callables on it. This process keeps no GPU (the gateway holds them all)."""
    from reliquary.constants import DEFAULT_BASE_MODEL, GRAD_NORM_SKIP_THRESHOLD, PROTOCOL_MODEL_ID
    from reliquary.trainer import miles_gateway
    from reliquary.trainer.audits import gateway_audit
    from reliquary.trainer.miles_engine import MilesState, MilesTrainStep, expected_weight_specs

    import signal

    settings = miles_gateway.miles_settings(base_model=DEFAULT_BASE_MODEL)   # no RELIQUARY_MILES_* needed
    miles_gateway.check_gateway_constants(settings["python"])

    def _terminate(signum, frame):           # a plain SIGTERM must still run the finally that stops the gateway
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _terminate)
    gateway = miles_gateway.launch_gateway(model_path, settings, base_model=PROTOCOL_MODEL_ID,
                                           grad_norm_skip=GRAD_NORM_SKIP_THRESHOLD, env=dict(os.environ))
    try:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""   # before any CUDA call here: the gateway's GPUs stay whole
        client = miles_gateway.WatchedClient(
            miles_gateway.create_full_training_client(gateway.base_url, PROTOCOL_MODEL_ID),
            alive=lambda: gateway.process.poll() is None)
        step_fn = MilesTrainStep(client, eos_ids=eos_ids, chunk=settings["chunk"],
                                 global_step_hint=version or 0)
        state_fn = MilesState(client, checkpoint_root=settings["output_dir"],
                              expected=expected_weight_specs(model_path), base_dir=model_path,
                              delete=miles_gateway.checkpoint_deleter(gateway.base_url))
        return gateway, None, step_fn, state_fn, gateway_audit(client, eos_ids=eos_ids)
    except BaseException:
        gateway.stop()
        raise


def run_forever(trainer, *, steps: int | None = None) -> str | None:
    """Step until stopped (each step waits for a full batch). A step that fails is fatal (the process restarts from
    the last adopted checkpoint, and the validator requeues what it held): the link already retried the validator,
    and a half-reported step must not be retried."""
    done = 0
    while steps is None or done < steps:
        result = trainer.run_once()
        if result == "draining":
            return "draining"
        if result == "trained":
            logger.info("async step %s", trainer.last_step)
        done += 1


__all__ = ["async_trainer_settings", "managed_runtime_identity", "resume_weights", "run_async_train_worker",
           "run_forever", "run_trainer_lifecycle", "settle_logging"]
