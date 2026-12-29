"""A Tinker order's gateway pod: the hosted order's trainer pod, running the Tinker LoRA gateway instead of the
async trainer (same image, ``reliquary-trainer-miles``; command ``python -m reliquary.tinker_market gateway``).

The platform rents it as it rents a hosted order's trainer pod and gives it the same variables:
``RELIQUARY_RL_TRAINER_URL`` (the validator front's root, with ``RELIQUARY_TASK_ID``; or its ``/rl/<task>``) and ``RELIQUARY_RL_TRAINER_TOKEN`` (its trainer
executor token, ``POST /admin/v1/executors``); plus ``RELIQUARY_TINKER_PUBLIC_URL`` (the pod's own HTTPS URL: the
customer's Tinker SDK and the miners' adapter downloads reach it there) and ``RELIQUARY_TINKER_API_KEY_SHA256S``
(the customer's keys; empty or absent for a managed order). The gateway serves only those keys and the config's
``api_key_sha256s`` (a managed order's loop key), and the pod refuses to start when both are empty. Optionally
``RELIQUARY_TINKER_TUNNEL_TOKEN``, the order's Cloudflare tunnel (its public URL's): once the gateway is ready the pod
runs ``cloudflared`` with it, so the pod needs no inbound port.

The pod reads its task (base model, LoRA rank) from the market (``GET .../trainer/tinker/config``), downloads the
base model, and starts the gateway in LoRA mode (``run_reliquary_tinker.py serve --mode lora``) with its market at
``<trainer url>/trainer`` and the executor token as the market token; the nonce secret is drawn here, once per pod
(only this gateway keys its jobs' draws). It runs until the gateway exits or the pod is stopped. While the gateway
lives the pod reads its config again every ``KEEPALIVE_S``: the market records the executor's heartbeat on each call,
which is how the platform tells a live pod from a dead one (an idle gateway calls its market for nothing else).
"""
from __future__ import annotations

import logging
import os
import secrets
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_ADAPTERS = 4
KEEPALIVE_S = 60.0
TUNNEL_TOKEN_ENV = "RELIQUARY_TINKER_TUNNEL_TOKEN"
API_KEYS_ENV = "RELIQUARY_TINKER_API_KEY_SHA256S"


def pod_settings(env: Mapping[str, str] = os.environ) -> dict:
    required = {}
    for name in ("RELIQUARY_RL_TRAINER_URL", "RELIQUARY_RL_TRAINER_TOKEN", "RELIQUARY_TINKER_PUBLIC_URL"):
        value = str(env.get(name, "")).strip()
        if not value:
            raise ValueError(f"a Tinker gateway pod needs {name}")
        required[name] = value
    trainer_url = required["RELIQUARY_RL_TRAINER_URL"].rstrip("/")
    task = str(env.get("RELIQUARY_TASK_ID", "")).strip()
    if task and not trainer_url.endswith(f"/rl/{task}"):
        # A rented pod gets the controller host's root and its task id, as a trainer pod does: its task's routes
        # are the front's /rl/<task>.
        from reliquary.miner.rl_task_choice import task_prefix

        trainer_url += task_prefix(task)
    return {"trainer_url": trainer_url,
            "token": required["RELIQUARY_RL_TRAINER_TOKEN"],
            "public_url": required["RELIQUARY_TINKER_PUBLIC_URL"].rstrip("/"),
            "adapters": int(env.get("RELIQUARY_TINKER_ADAPTERS", "") or DEFAULT_ADAPTERS),
            "tunnel_token": str(env.get(TUNNEL_TOKEN_ENV, "")).strip() or None}


CONFIG_WAIT_S = 1800.0
"""How long a starting pod waits for its market to know its order (within the platform's hour to be ready)."""
CONFIG_RETRY_S = 15.0
_CONFIG_RETRIED = frozenset({404, 429, 500, 502, 503, 504})
"""404: a just-placed order the base market has not read yet (its registry pass can take minutes); the rest:
the front or the market briefly down. Any other status (a refused token) fails at once."""


def read_config(pod: dict, get: Callable[..., object] | None = None, *, wait_s: float = CONFIG_WAIT_S,
                sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic) -> dict:
    """The task this pod serves, from its market. A pod is rented as soon as its order is placed, and its market
    may learn of the order minutes later: an unknown order, or a market out of reach, is asked again every
    ``CONFIG_RETRY_S`` for up to ``wait_s`` (exiting would end the pod, and the platform would not rent the same
    node again)."""
    import httpx

    deadline = clock() + wait_s
    while True:
        try:
            response = (get or httpx.get)(f"{pod['trainer_url']}/trainer/tinker/config",
                                          headers={"Authorization": f"Bearer {pod['token']}"}, timeout=30)
            status, problem = response.status_code, f"HTTP {response.status_code}"
        except httpx.TransportError as exc:
            status, problem = None, f"{type(exc).__name__}: {exc}"
        if status is not None and status not in _CONFIG_RETRIED:
            break
        if clock() >= deadline:
            if status is None:
                raise RuntimeError(f"the market stayed out of reach for {wait_s:.0f} s ({problem})")
            break
        logger.warning("tinker gateway pod: no config yet (%s); asking again in %.0f s", problem, CONFIG_RETRY_S)
        sleep(CONFIG_RETRY_S)
    response.raise_for_status()
    config = response.json()
    if not config.get("model_id"):
        raise RuntimeError(f"the market named no task for this pod: {config}")
    return config


def gateway_command(model_path, settings: dict, pod: dict, config: dict) -> list[str]:
    """The LoRA gateway (``run_reliquary_tinker.py serve --mode lora``) on this pod's GPUs: its market, its public
    URL (adapter downloads), its task (its checkpoints' keys), the order's LoRA rank and base model; the LoRA
    mode's memory defaults are the launcher's."""
    extra = (f"--tinker-base-model {config['model_id']} --tinker-market-url {pod['trainer_url']}/trainer "
             f"--tinker-public-url {pod['public_url']} --tinker-task-id {config['task_id']}")
    if settings["extra_args"]:
        extra += " " + settings["extra_args"]
    if config.get("vision"):
        extra += " " + vision_args(config["model_id"])
    gpus = str(settings["gpus"])
    ep = int(settings.get("ep", 1))
    return [settings["python"], settings["launcher"], "serve", "--mode", "lora",
            "--hf-checkpoint", str(model_path), "--model-type", settings["model_type"], "--tp", str(settings["tp"]),
            "--ep", str(ep),
            "--actor-num-gpus", gpus, "--num-gpus-per-node", gpus, "--tinker-port", str(settings["port"]),
            "--lora-rank", str(int(config.get("max_lora_rank") or 32)), "--n-adapters", str(pod["adapters"]),
            "--output-dir", str(settings["output_dir"]), "--extra-args", extra]


def vision_args(model_id: str) -> str:
    """A gateway that trains images: the family's multimodal provider (after the model type's own, so it wins) and
    the gateway's image preprocessing."""
    from reliquary.models.registry import family_for_repo

    family = family_for_repo(model_id)
    provider = family.lora.vision_provider if family is not None and family.lora is not None else None
    if provider is None:
        raise RuntimeError(f"the market asks for images but {model_id} has no vision provider")
    return f"--tinker-vision --custom-model-provider-path {provider}"


def pod_keys(env: Mapping[str, str], config: Mapping) -> str:
    """The key digests the gateway serves: the pod's variable and the config's list, comma-joined. An empty list
    would let the gateway take any key, so it raises instead."""
    listed = config.get("api_key_sha256s") or []
    if not isinstance(listed, (list, tuple)):
        raise RuntimeError(f"the config's api_key_sha256s is not a list: {type(listed).__name__}")
    keys: list[str] = []
    for key in [*str(env.get(API_KEYS_ENV, "") or "").split(","), *listed]:
        key = str(key).strip()
        if key and key not in keys:
            keys.append(key)
    if not keys:
        raise RuntimeError("no API key for the gateway")
    return ",".join(keys)


def gateway_env(pod: dict, env: Mapping[str, str], config: Mapping) -> dict:
    """The gateway's environment: its key list (``pod_keys``), the market token (the executor token) and a nonce
    secret drawn for this pod; never the tunnel token."""
    out = {k: v for k, v in env.items() if k != TUNNEL_TOKEN_ENV}
    return {**out, API_KEYS_ENV: pod_keys(env, config), "RELIQUARY_TINKER_MARKET_TOKEN": pod["token"],
            "RELIQUARY_TINKER_NONCE_SECRET": secrets.token_hex(32),
            "RELIQUARY_TINKER_INTERNAL_TOKEN": pod.get("internal_token", "")}


def tunnel_command() -> list[str]:
    """``cloudflared`` running the order's tunnel (its token in ``TUNNEL_TOKEN``, never on the command line). The
    tunnel's ingress (its hostname to ``http://127.0.0.1:<gateway port>``) is set by the platform that created it."""
    return ["cloudflared", "tunnel", "--no-autoupdate", "run"]


FINAL_SAVE_TIMEOUT_S = 300


def final_save(pod: dict, gateway_url: str, post: Callable[..., object] | None = None,
               saved: list | None = None) -> None:
    """Ask the gateway to save every adapter once more, then tell the market which models it saved. ``saved`` keeps
    the gateway's model ids once it answered, so a retry only repeats the market's call."""
    import httpx

    post = post or httpx.post
    saved = saved if saved is not None else []
    if not saved:
        reply = post(f"{gateway_url}/internal/final_save", timeout=FINAL_SAVE_TIMEOUT_S,
                     headers={"Authorization": f"Bearer {pod.get('internal_token', '')}"})
        reply.raise_for_status()
        saved.append(list(reply.json().get("model_ids", [])))
    reply = post(f"{pod['trainer_url']}/trainer/tinker/checkpoints/final-done",
                 headers={"Authorization": f"Bearer {pod['token']}"}, json={"model_ids": saved[0]}, timeout=30)
    reply.raise_for_status()


def keep_alive(pod: dict, alive: Callable[[], bool], *, get: Callable[..., object] | None = None,
               post: Callable[..., object] | None = None, gateway_url: str = "",
               sleep: Callable[[float], None] = time.sleep, every_s: float = KEEPALIVE_S) -> None:
    """While ``alive()``: read the config again every ``every_s`` (the executor's heartbeat). A failed read is
    logged; the platform judges the pod by the heartbeats that arrive. On the first config with ``stopped`` the
    final save runs in a thread (it can take minutes, the beats go on); a failed one is retried on a later beat,
    and none runs after the market has the final-done."""
    worker = None
    result: dict = {}
    saved: list = []

    def _save() -> None:
        try:
            final_save(pod, gateway_url, post, saved)
            result["done"] = True
        except Exception as exc:  # noqa: BLE001 - the next beat retries
            logger.warning("tinker gateway pod: final save failed (%s)", exc)

    while alive():
        try:
            config = read_config(pod, get=get, wait_s=0)
            if config.get("stopped") and (worker is None or not worker.is_alive()) and not result.get("done"):
                worker = threading.Thread(target=_save, daemon=True)
                worker.start()
        except Exception as exc:  # noqa: BLE001 - the next beat retries
            logger.warning("tinker gateway pod: heartbeat failed (%s)", exc)
        if worker is not None and worker.is_alive():
            worker.join(every_s)
        else:
            sleep(every_s)
    if worker is not None:
        worker.join(FINAL_SAVE_TIMEOUT_S + 30)


def gateway_defaults(model_id: str) -> dict[str, str]:
    """The Miles variables a pod defaults: the registry's Tinker TP (1 for a model outside it), model type, and a
    family's extra args (its native LoRA targets, its gateway context, its log-prob backend, its routing replay)."""
    from reliquary.models.registry import family_for_repo

    family = family_for_repo(model_id)
    tp = family.lora.tp if family is not None and family.lora is not None else 1
    ep = family.lora.ep if family is not None and family.lora is not None else 1
    defaults = {"RELIQUARY_MILES_TP": str(tp), "RELIQUARY_MILES_EP": str(ep), "RELIQUARY_MILES_EXTRA_ARGS": ""}
    # Whatever the family's state: a market opened before its family closed still boots its gateway.
    base = next((b for b in family.bases if b.repo == model_id), None) if family is not None else None
    if family is not None and family.lora is not None and base is not None and base.miles_model_type:
        defaults["RELIQUARY_MILES_MODEL_TYPE"] = base.miles_model_type
    from reliquary.moe.routing import routing_shape

    pinned = []
    if defaults.get("RELIQUARY_MILES_MODEL_TYPE") and family.lora.native_targets:
        pinned.append(f"--megatron-to-hf-mode raw --target-modules {family.lora.native_targets}")
    context = family.lora.gateway_context if family is not None and family.lora is not None else None
    if context:
        pinned.append(f"--max-tokens-per-gpu {int(context)} --recompute-granularity full --recompute-method uniform "
                      "--recompute-num-layers 1")
    backend = family.lora.log_probs_backend if family is not None and family.lora is not None else None
    if backend:
        pinned.append(f"--log-probs-backend {backend}")
    shape = routing_shape(family) if family is not None else None
    if shape is not None and defaults.get("RELIQUARY_MILES_MODEL_TYPE"):
        pinned.append(
            f"--use-rollout-routing-replay --tinker-routing {shape.layers},{shape.top_k},{shape.experts} "
            f"--tinker-routing-stats-epsilon {family.moe_audit.inv_epsilon}")
    defaults["RELIQUARY_MILES_EXTRA_ARGS"] = " ".join(pinned)
    return defaults


def expert_parallel(miles_env: Mapping[str, str]) -> int:
    """``RELIQUARY_MILES_EP`` (default 1), at least 1."""
    raw = str(miles_env.get("RELIQUARY_MILES_EP", "") or "1").strip()
    if not raw.isdigit() or int(raw) < 1:
        raise ValueError(f"RELIQUARY_MILES_EP={raw!r} is not a positive integer")
    return int(raw)


def pod_miles_env(model_id: str, env: Mapping[str, str]) -> dict[str, str]:
    """The Miles variables of a pod: the registry defaults under the pod's env. A family's registry extra args (native
    LoRA targets, routing replay) stay present, after the env's own, when the env sets its own."""
    defaults = gateway_defaults(model_id)
    merged = {**defaults, **env}
    pinned = defaults["RELIQUARY_MILES_EXTRA_ARGS"]
    given = merged.get("RELIQUARY_MILES_EXTRA_ARGS")
    if pinned and given is not None and pinned not in given:
        merged["RELIQUARY_MILES_EXTRA_ARGS"] = f"{given.strip()} {pinned}".strip()
    return merged


def run(env: Mapping[str, str] = os.environ) -> int:
    from huggingface_hub import snapshot_download

    from reliquary.trainer import miles_gateway

    pod = pod_settings(env)
    pod["internal_token"] = secrets.token_urlsafe(32)  # guards the gateway's /internal routes, once per start
    config = read_config(pod)
    pod_keys(env, config)   # no key, no start
    logger.info("tinker gateway pod for %s on %s@%s", config["task_id"], config["model_id"], config["model_revision"])
    model_path = snapshot_download(config["model_id"], revision=config["model_revision"])
    # LoRA mode keeps the launcher's 8192 tokens per GPU and full recompute (an 8B base on 80 GB, T18), not the
    # full-training pod's 64k defaults; TP defaults to the registry's Tinker spec, the order's env overrides it.
    miles_env = pod_miles_env(config["model_id"], env)
    settings = {**miles_gateway.miles_settings(miles_env, base_model=config["model_id"]),
                "ep": expert_parallel(miles_env)}
    if settings["gpus"] % (settings["tp"] * settings["ep"]):
        raise ValueError(f"{settings['gpus']} GPUs do not split into TP {settings['tp']} x EP {settings['ep']}")
    miles_gateway._ray_stop()

    def _terminate(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _terminate)
    gateway = miles_gateway.GatewayProcess(gateway_command(model_path, settings, pod, config),
                                           log_path=Path(settings["output_dir"]) / "gateway.log",
                                           env=gateway_env(pod, env, config),
                                           base_url=f"http://127.0.0.1:{settings['port']}")
    tunnel = None
    try:
        gateway.wait_ready(timeout_s=settings["ready_s"])
        if pod["tunnel_token"]:
            tunnel = subprocess.Popen(tunnel_command(),
                                      env={**gateway_env(pod, env, config), "TUNNEL_TOKEN": pod["tunnel_token"]})
            logger.info("tinker gateway pod: serving %s through its tunnel", pod["public_url"])
        keep_alive(pod, lambda: gateway.process.poll() is None and (tunnel is None or tunnel.poll() is None),
                   gateway_url=f"http://127.0.0.1:{settings['port']}")
        return gateway.process.poll() or (tunnel.poll() if tunnel is not None else 0) or 1
    finally:
        if tunnel is not None and tunnel.poll() is None:
            tunnel.terminate()
        gateway.stop()
