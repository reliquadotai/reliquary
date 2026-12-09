"""A Tinker order's gateway pod: the hosted order's trainer pod, running the Tinker LoRA gateway instead of the
async trainer (same image, ``reliquary-trainer-miles``; command ``python -m reliquary.tinker_market gateway``).

The platform rents it as it rents a hosted order's trainer pod and gives it the same variables:
``RELIQUARY_RL_TRAINER_URL`` (the validator front's ``/rl/<task>``) and ``RELIQUARY_RL_TRAINER_TOKEN`` (its trainer
executor token, ``POST /admin/v1/executors``); plus ``RELIQUARY_TINKER_PUBLIC_URL`` (the pod's own HTTPS URL: the
customer's Tinker SDK and the miners' adapter downloads reach it there) and ``RELIQUARY_TINKER_API_KEY_SHA256S``
(the customer's keys, the only ones the gateway serves).

The pod reads its task (base model, LoRA rank) from the market (``GET .../trainer/tinker/config``), downloads the
base model, and starts the gateway in LoRA mode (``run_reliquary_tinker.py serve --mode lora``) with its market at
``<trainer url>/trainer`` and the executor token as the market token; the nonce secret is drawn here, once per pod
(only this gateway keys its jobs' draws). It runs until the gateway exits or the pod is stopped.
"""
from __future__ import annotations

import logging
import os
import secrets
import signal
from collections.abc import Callable, Mapping
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_ADAPTERS = 4


def pod_settings(env: Mapping[str, str] = os.environ) -> dict:
    required = {}
    for name in ("RELIQUARY_RL_TRAINER_URL", "RELIQUARY_RL_TRAINER_TOKEN", "RELIQUARY_TINKER_PUBLIC_URL",
                 "RELIQUARY_TINKER_API_KEY_SHA256S"):
        value = str(env.get(name, "")).strip()
        if not value:
            raise ValueError(f"a Tinker gateway pod needs {name}")
        required[name] = value
    return {"trainer_url": required["RELIQUARY_RL_TRAINER_URL"].rstrip("/"),
            "token": required["RELIQUARY_RL_TRAINER_TOKEN"],
            "public_url": required["RELIQUARY_TINKER_PUBLIC_URL"].rstrip("/"),
            "adapters": int(env.get("RELIQUARY_TINKER_ADAPTERS", "") or DEFAULT_ADAPTERS)}


def read_config(pod: dict, get: Callable[..., object] | None = None) -> dict:
    """The task this pod serves, from its market."""
    import httpx

    response = (get or httpx.get)(f"{pod['trainer_url']}/trainer/tinker/config",
                                  headers={"Authorization": f"Bearer {pod['token']}"}, timeout=30)
    response.raise_for_status()
    config = response.json()
    if not config.get("model_id"):
        raise RuntimeError(f"the market named no task for this pod: {config}")
    return config


def gateway_command(model_path, settings: dict, pod: dict, config: dict) -> list[str]:
    """The LoRA gateway (``run_reliquary_tinker.py serve --mode lora``) on this pod's GPUs: its market, its public
    URL (adapter downloads), the order's LoRA rank and base model; the LoRA mode's memory defaults are the
    launcher's."""
    extra = (f"--tinker-base-model {config['model_id']} --tinker-market-url {pod['trainer_url']}/trainer "
             f"--tinker-public-url {pod['public_url']}")
    if settings["extra_args"]:
        extra += " " + settings["extra_args"]
    gpus = str(settings["gpus"])
    return [settings["python"], settings["launcher"], "serve", "--mode", "lora",
            "--hf-checkpoint", str(model_path), "--model-type", settings["model_type"], "--tp", str(settings["tp"]),
            "--actor-num-gpus", gpus, "--num-gpus-per-node", gpus, "--tinker-port", str(settings["port"]),
            "--lora-rank", str(int(config.get("max_lora_rank") or 32)), "--n-adapters", str(pod["adapters"]),
            "--output-dir", str(settings["output_dir"]), "--extra-args", extra]


def gateway_env(pod: dict, env: Mapping[str, str] = os.environ) -> dict:
    """The gateway's environment: the market token (the executor token) and a nonce secret drawn for this pod."""
    return {**env, "RELIQUARY_TINKER_MARKET_TOKEN": pod["token"],
            "RELIQUARY_TINKER_NONCE_SECRET": secrets.token_hex(32)}


def run(env: Mapping[str, str] = os.environ) -> int:
    from huggingface_hub import snapshot_download

    from reliquary.trainer import miles_gateway

    pod = pod_settings(env)
    config = read_config(pod)
    logger.info("tinker gateway pod for %s on %s@%s", config["task_id"], config["model_id"], config["model_revision"])
    model_path = snapshot_download(config["model_id"], revision=config["model_revision"])
    # LoRA mode keeps the launcher's 8192 tokens per GPU and full recompute (an 8B base on 80 GB, T18): not the
    # full-training pod's 64k defaults, nor its TP.
    from reliquary.tinker_market.task import TINKER_MODEL_TYPES

    defaults = {"RELIQUARY_MILES_TP": "1", "RELIQUARY_MILES_EXTRA_ARGS": ""}
    if config["model_id"] in TINKER_MODEL_TYPES:
        defaults["RELIQUARY_MILES_MODEL_TYPE"] = TINKER_MODEL_TYPES[config["model_id"]]
    settings = miles_gateway.miles_settings({**defaults, **env}, base_model=config["model_id"])
    miles_gateway._ray_stop()

    def _terminate(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _terminate)
    gateway = miles_gateway.GatewayProcess(gateway_command(model_path, settings, pod, config),
                                           log_path=Path(settings["output_dir"]) / "gateway.log",
                                           env=gateway_env(pod, env), base_url=f"http://127.0.0.1:{settings['port']}")
    try:
        gateway.wait_ready(timeout_s=settings["ready_s"])
        return gateway.process.wait()
    finally:
        gateway.stop()
