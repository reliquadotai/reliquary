"""A miner of the Tinker markets of one base model: one vLLM engine on the base model, the adapters of every
market's customers mixed in its batches, generating without a pause.

Three things run at once (``TinkerMiner.run``):

* **the engine** (the calling thread): jobs join the running vLLM engine as soon as they are ready (continuous
  batching, ``add_group``), each under the forced draw (``draw_extra_args``: the lease draw keyed by the job's nonce,
  at the job's temperature) and its adapter; the engine is stepped in short slices and never waits on the network;
  a job leaves it when its own last sequence ends and goes to the submitters at once;
* **leasing** (a thread): keeps the engine fed from every market (``markets``, kept current by ``follow.py``), signed,
  the adapters held named so warm jobs come first; it holds at most ``max_jobs`` (running, ready or waiting for an
  adapter), and long-polls only when it holds none; it also posts the miner's offer;
* **adapters and submissions** (thread pools): a job's adapter (one uncompressed tar per export, checked against its
  sha256, kept in an LRU cache) is fetched in the background, once for every job naming it, while the engine
  generates the others; each finished job is submitted signed, retried on network errors until its lease ends.

On a replay base (``routing_shape``) each sequence carries the sha256 of its canonical routing, and the routing
itself when the job says ``"upload"``; the bytes stay in the spool, and the lease thread answers the market's reveal
requests from it (every listed market, and for the spool ttl each market it delivered to).

A job the engine cannot serve (adapter fetch failed) is left to expire: another miner takes it with the same nonce.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import logging
import os
import shutil
import tarfile
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from reliquary.tinker_market import signing
from reliquary.tinker_market.jobs import LEASE_TOKENS_PER_S

logger = logging.getLogger(__name__)

DRAW = "gumbel_max"
ASK_EVERY_S = 600.0            # an offer lives an hour on the market (token_auction.ASK_TTL_SECONDS)
STEP_S = 0.5                   # one engine slice: the engine thread takes new jobs and hands finished ones between
LEASE_BASE_S = 60.0            # the board's default lease (JobBoard.lease_s): with max_tokens / LEASE_TOKENS_PER_S,
                               # how long the miner keeps resubmitting a job (the market refuses it after its lease)
SUBMIT_BACKOFF_S = (1.0, 2.0, 4.0, 8.0, 15.0)   # then 15 s between tries, until the lease ends
ENGINE_FAILURES_TO_EXIT = 3    # consecutive failed engine slices: the engine is dead, exit for a restart
HEARTBEAT_S = 15.0             # a full miner still calls its markets this often (per-base market liveness)
NOT_ADMITTED_BACKOFF_S = 30.0  # a market that did not admit its offer is asked again after this
IDLE_LEASE_S = 0.5             # between two lease calls while the miner holds all it can
REVEAL_POLL_S = 10.0           # between two reveal-request polls of a market


def draw_extra_args(nonce: str, rollout_index: int, temperature: float, draw: dict | None = None,
                    offset: int = 0) -> dict:
    """The vLLM ``extra_args`` of sequence ``rollout_index`` of a job: the lease draw (``protocol.rl_draw``) with
    prompt 0 and checkpoint 0. The job's ``draw`` (kind and warp) when it has one, else Gumbel-max at the job's
    temperature over the full vocabulary; the draw starts at model-token position ``offset``."""
    from reliquary.miner.vllm_generation import forced_seed_extra_args
    from reliquary.protocol.rl_draw import lease_draw_context

    kind = DRAW
    warp = {"t": float(temperature), "top_k": 0, "top_p": 1.0, "min_p": 0.0}
    if draw:
        kind = str(draw["kind"])
        warp = {name: draw[name] for name in ("t", "top_k", "top_p", "min_p")}
    return forced_seed_extra_args(**lease_draw_context(nonce, 0, 0), rollout_index=int(rollout_index),
                                  base_offset=int(offset), draw=kind, warp=warp)


def draw_keys(nonce: str, rollout_index: int, length: int) -> list[int]:
    """The Gumbel key of every token of that sequence: what the gateway registers and the training forward checks.
    Imported by the Miles gateway's market sampler (``miles/tinker/market_sampler.py``)."""
    from reliquary.environment.forced_sampling import gumbel_key
    from reliquary.protocol.rl_draw import lease_uniforms

    return [gumbel_key(u) for u in lease_uniforms(nonce, 0, 0, int(rollout_index), int(length))]


class AdapterCache:
    """sha256 -> extracted PEFT dir, at most ``max_adapters`` on disk (least recently used evicted)."""

    def __init__(self, root: Path, *, max_adapters: int = 64,
                 fetch: Callable[[str], bytes] | None = None, published_vllm_form: bool = False) -> None:
        self.root = Path(root)
        self.published_vllm_form = published_vllm_form     # the base's adapters come in vLLM form: no rewrite
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_adapters = max_adapters
        self._fetch = fetch or _http_get
        self._lru: OrderedDict[str, Path] = OrderedDict()
        self._ids: dict[str, int] = {}
        self._lock = threading.Lock()           # the fetch threads and the lease thread share the cache
        for path in sorted(self.root.iterdir()):
            if path.is_dir() and len(path.name) == 64:
                self._lru[path.name] = path

    def held(self) -> list[str]:
        with self._lock:
            return list(self._lru)

    def lora_id(self, sha256: str) -> int:
        with self._lock:
            return self._ids.setdefault(sha256, len(self._ids) + 1)

    def cached(self, sha256: str) -> Path | None:
        """The adapter's dir when it is held (marked recently used), else None: no fetch."""
        with self._lock:
            if sha256 not in self._lru:
                return None
            self._lru.move_to_end(sha256)
            return self._lru[sha256]

    def get(self, sha256: str, url: str) -> Path:
        held = self.cached(sha256)
        if held is not None:
            return held
        blob = self._fetch(url)
        if hashlib.sha256(blob).hexdigest() != sha256:
            raise ValueError(f"adapter {sha256[:12]}: content does not match its hash")
        tmp = self.root / f".{sha256}.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        with tarfile.open(fileobj=io.BytesIO(blob)) as tar:
            tar.extractall(tmp, filter="data")
        if not (tmp / "adapter_config.json").exists():
            shutil.rmtree(tmp, ignore_errors=True)
            raise ValueError(f"adapter {sha256[:12]}: no adapter_config.json")
        try:
            if not self.published_vllm_form:
                to_vllm_form(tmp)
        except Exception:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        final = self.root / sha256
        evicted = []
        with self._lock:
            os.replace(tmp, final)
            self._lru[sha256] = final
            while len(self._lru) > self.max_adapters:
                evicted.append(self._lru.popitem(last=False)[1])
        for path in evicted:
            shutil.rmtree(path, ignore_errors=True)
        return final


_SPLIT_QKV = ("in_proj_q", "in_proj_k", "in_proj_v")


def to_vllm_form(adapter_dir: Path) -> int:
    """Rewrite an exported adapter in place into the form vLLM loads, and return its largest module rank.

    Tinker's export (like Thinking Machines') adapts a Qwen3.5 GatedDeltaNet's fused ``in_proj_qkv`` as three LoRAs,
    ``in_proj_q/k/v``; vLLM knows ``in_proj_qkv`` only. The three become one LoRA on ``in_proj_qkv`` with the same
    product: their A's stacked and their B's block-diagonal (rank 3r), or, when the three share one A, that A and
    their B's stacked (rank r). The scaling (``lora_alpha / r`` of the config) is unchanged."""
    import json

    import torch
    from safetensors.torch import load_file, save_file

    weights_path = Path(adapter_dir) / "adapter_model.safetensors"
    config_path = Path(adapter_dir) / "adapter_config.json"
    if not weights_path.exists():                 # another weights format: vLLM reads it as it is
        return 0
    tensors = load_file(str(weights_path))
    split = sorted({k[: -len(".in_proj_q.lora_A.weight")] for k in tensors if k.endswith(".in_proj_q.lora_A.weight")})
    for prefix in split:
        a = [tensors.pop(f"{prefix}.{m}.lora_A.weight") for m in _SPLIT_QKV]
        b = [tensors.pop(f"{prefix}.{m}.lora_B.weight") for m in _SPLIT_QKV]
        if all(torch.equal(a[0], x) for x in a[1:]):
            fused_a, fused_b = a[0], torch.cat(b, dim=0)
        else:
            fused_a, fused_b = torch.cat(a, dim=0), torch.block_diag(*b)
        tensors[f"{prefix}.in_proj_qkv.lora_A.weight"] = fused_a.contiguous()
        tensors[f"{prefix}.in_proj_qkv.lora_B.weight"] = fused_b.contiguous()
    if any(".in_proj_k." in k or ".in_proj_v." in k for k in tensors):
        raise ValueError("an in_proj_k/in_proj_v LoRA without its in_proj_q sibling")
    if split:
        save_file(tensors, str(weights_path), metadata={"format": "pt"})
        config = json.loads(config_path.read_text())
        targets = config.get("target_modules")
        if isinstance(targets, list):
            out = []
            for name in targets:
                head, _, leaf = name.rpartition(".")
                if leaf in _SPLIT_QKV:
                    name = f"{head}.in_proj_qkv" if head else "in_proj_qkv"
                if name not in out:
                    out.append(name)
            config["target_modules"] = out
            config_path.write_text(json.dumps(config, indent=1))
    return max((int(t.shape[0]) for k, t in tensors.items() if k.endswith("lora_A.weight")), default=0)


def vllm_max_lora_rank(model_dir: Path | str, max_lora_rank: int, *, published_vllm_form: bool = False) -> int:
    """The engine's ``max_lora_rank`` for adapters of rank ``max_lora_rank`` on this base: three times it on a model
    with GatedDeltaNet layers (``to_vllm_form``'s in_proj_qkv), unless the base's adapters are published in vLLM
    form already (``published_vllm_form``: no stacking), rounded up to a rank vLLM accepts."""
    import json

    config = json.loads((Path(model_dir) / "config.json").read_text())
    text = config.get("text_config") or config
    stacked = not published_vllm_form and "linear_attention" in (text.get("layer_types") or [])
    needed = max_lora_rank * (3 if stacked else 1)
    allowed = (1, 8, 16, 32, 64, 128, 256, 320, 512)     # vllm.config.lora.MaxLoRARanks
    return next((r for r in allowed if r >= needed), needed)


def _http_get(url: str) -> bytes:
    import requests

    response = requests.get(url, timeout=120)
    response.raise_for_status()
    return response.content


class TinkerMiner:
    def __init__(self, *, hotkey: str, sign: Callable[[bytes], str], validator_hotkey: str, generator: Any,
                 cache: AdapterCache, eos_ids: list[int], market_url: str | None = None,
                 post: Callable[[str, dict], dict] | None = None, max_jobs: int = 32, wait_s: float = 15.0,
                 lora_request_class: Any = None, now: Callable[[], float] = time.time,
                 ask_alpha_per_mtoken: float | None = None, ask_capacity: int = 16, adapter_workers: int = 4,
                 submit_workers: int = 16, step_s: float = STEP_S, max_samples: int | None = None,
                 routing_shape: Any = None, spool: Any = None, ask_usd_per_munits: float | None = None,
                 max_context: int | None = None, max_images: int = 0) -> None:
        self.markets: list[str] = [] if market_url is None else [market_url.rstrip("/")]
        self.hotkey = hotkey
        self._sign = sign
        self.validator_hotkey = validator_hotkey
        self.generator = generator
        self.cache = cache
        self.eos_ids = list(eos_ids)
        self._post = post or _http_post
        self.max_jobs = max_jobs
        self.wait_s = wait_s
        self._lora_request_class = lora_request_class
        self._now = now
        self._refused: dict[str, str] = {}      # market -> its last refusal, logged once
        # Its offer on markets priced by auction (alpha per million verified tokens, jobs held at once), posted
        # to each market at start and every ASK_EVERY_S; None: no offer (served at the ceiling for now).
        self.ask_alpha_per_mtoken = ask_alpha_per_mtoken
        self.ask_capacity = int(ask_capacity)
        self._asked: dict[str, float] = {}
        # Per-base markets: its USD offer (per million work units), the longest context it takes, and its
        # liveness (a heartbeat even when full) and back-off after a "not admitted".
        self.ask_usd_per_munits = ask_usd_per_munits
        self.max_context = max_context
        # The most images a prompt may hold for its engine (an engine started with images); 0: text jobs only.
        self.max_images = int(max_images)
        self._contacted: dict[str, float] = {}       # market -> its last contact
        self._backoff_until: dict[str, float] = {}
        self.step_s = step_s
        # Sequences held at most before leasing again: the engine's batch (a lease runs from its grant, queued
        # sequences included). One lease call adds at most the market's LEASE_MAX_SAMPLES on top.
        self.max_samples = int(max_samples or getattr(generator, "max_num_seqs", None) or 256)
        if cache is not None and cache.max_adapters <= max_jobs:
            raise ValueError(f"the adapter cache ({cache.max_adapters}) must hold more than max_jobs ({max_jobs}): "
                             "an adapter a held job names must stay on disk until the engine loads it")
        # Replay base: the routing shape and the spool of canonical routing bytes (both None on a plain base).
        if routing_shape is not None and spool is None:
            raise ValueError("a replay base needs a routing spool")
        self.routing_shape = routing_shape
        self.spool = spool
        self._polled: dict[str, float] = {}     # market -> its last reveal-request poll
        self._delivered: dict[str, float] = {}  # market -> its last replay delivery: polled for reveals within the
                                                # spool ttl, listed or not
        self._engine_failures = 0
        # Jobs held: ready to start, waiting for their adapter (by sha256), in the engine. One lock for all three.
        self._lock = threading.Lock()
        self._ready: deque[tuple[str, dict, Any, float]] = deque()          # (market, job, lora, resubmit until)
        self._waiting: dict[str, list[tuple[str, dict, float]]] = {}       # sha256 -> jobs naming it
        self._running: dict[str, tuple[str, dict, float]] = {}             # job id -> (market, job, until)
        self._wake = threading.Event()                                      # a job became ready
        self._adapters = ThreadPoolExecutor(adapter_workers, thread_name_prefix="tinker-adapter")
        self._submitters = ThreadPoolExecutor(submit_workers, thread_name_prefix="tinker-submit")
        self.submitted = 0                                                  # jobs the markets accepted

    def set_markets(self, urls: list[str]) -> None:
        """The markets to lease from (``<front>/rl/<task>``), best first."""
        self.markets = [u.rstrip("/") for u in urls]

    def _lora(self, sha256: str, path: Path):
        cls = self._lora_request_class
        if cls is None:
            from vllm.lora.request import LoRARequest as cls
        return cls(sha256[:16], self.cache.lora_id(sha256), str(path))

    def _free_tokens(self) -> int | None:
        probe = getattr(self.generator, "free_tokens", None)
        try:
            free = probe() if callable(probe) else None
        except Exception:  # noqa: BLE001 - unknown free space: the old lease rule
            return None
        return int(free) if isinstance(free, (int, float)) else None

    def lease_from(self, url: str, max_jobs: int, wait_s: float) -> list[dict]:
        at = int(self._now())
        held = self.cache.held() if self.cache is not None else []
        free = self._free_tokens()
        body = {"miner_hotkey": self.hotkey, "at": at, "max_jobs": max_jobs, "adapters_held": held,
                "wait_s": wait_s}
        extra = {k: v for k, v in (("free_tokens", free), ("max_context", self.max_context),
                                   ("max_images", self.max_images or None)) if v is not None}
        body |= extra
        body["signature"] = self._sign(signing.build_lease_binding(
            hotkey=self.hotkey, at=at, max_jobs=max_jobs, adapters_held=held,
            validator_hotkey=self.validator_hotkey, path="/tinker/lease", **extra))
        reply = self._post(f"{url}/tinker/lease", body)
        self._contacted[url] = self._now()
        if reply.get("reason") in ("not_admitted", "no_offer"):
            self._backoff_until[url] = self._now() + NOT_ADMITTED_BACKOFF_S
            logger.info("market %s: %s (cutoff %s USD per M units)", url, reply["reason"],
                        reply.get("cutoff_usd_per_munits"))
        if reply.get("error"):
            if self._refused.get(url) != reply["error"]:
                logger.warning("market %s refused the lease: %s", url, reply["error"])
            self._refused[url] = reply["error"]
            return []
        self._refused.pop(url, None)
        return reply.get("jobs") or []

    def lease(self, max_jobs: int, wait_s: float) -> list[tuple[str, dict]]:
        """Up to ``max_jobs`` jobs across the markets, best market first; only the last one asked waits for work
        (its long poll, ``wait_s``), and only when the others gave none."""
        leased: list[tuple[str, dict]] = []
        for i, url in enumerate(self.markets):
            room = max_jobs - len(leased)
            if room <= 0:
                break
            if self._backoff_until.get(url, -1e18) > self._now():
                continue
            wait = wait_s if i == len(self.markets) - 1 and not leased else 0.0
            leased += [(url, job) for job in self.lease_from(url, room, wait)]
        return leased

    def submit(self, url: str, job_id: str, sequences: list[dict]) -> dict:
        at = int(self._now())
        body = {"miner_hotkey": self.hotkey, "at": at, "job_id": job_id, "sequences": sequences}
        body["signature"] = self._sign(signing.build_submit_binding(
            hotkey=self.hotkey, at=at, job_id=job_id, sequences=sequences, validator_hotkey=self.validator_hotkey,
            path="/tinker/submit"))
        return self._post(f"{url}/tinker/submit", body)

    def post_asks(self) -> None:
        """Post its offer to each market not asked within ``ASK_EVERY_S``."""
        if self.ask_usd_per_munits is not None:
            self._post_usd_asks()
            return
        if self.ask_alpha_per_mtoken is None:
            return
        micro = int(round(float(self.ask_alpha_per_mtoken) * 1e6))
        for url in self.markets:
            if self._now() - self._asked.get(url, -1e18) < ASK_EVERY_S:
                continue
            at = int(self._now())
            body = {"miner_hotkey": self.hotkey, "at": at, "micro_alpha_per_mtoken": micro,
                    "capacity": self.ask_capacity}
            body["signature"] = self._sign(signing.build_ask_binding(
                hotkey=self.hotkey, at=at, micro_alpha_per_mtoken=micro, capacity=self.ask_capacity,
                validator_hotkey=self.validator_hotkey, path="/tinker/ask"))
            try:
                reply = self._post(f"{url}/tinker/ask", body)
            except Exception as error:  # noqa: BLE001 - asked again next round
                logger.warning("tinker ask to %s failed (%s)", url, error)
                continue
            self._asked[url] = self._now()
            if reply.get("accepted"):
                logger.info("tinker ask on %s: %.3f alpha/Mtok, %d jobs", url, self.ask_alpha_per_mtoken,
                            self.ask_capacity)
            elif reply.get("error") != "not_auctioned":
                logger.warning("tinker ask on %s refused: %s", url, reply.get("error"))

    def _post_usd_asks(self) -> None:
        micro = int(round(float(self.ask_usd_per_munits) * 1e6))
        for url in self.markets:
            if self._now() - self._asked.get(url, -1e18) < ASK_EVERY_S:
                continue
            at = int(self._now())
            body = {"miner_hotkey": self.hotkey, "at": at, "micro_usd_per_munits": micro}
            body["signature"] = self._sign(signing.build_ask_usd_binding(
                hotkey=self.hotkey, at=at, micro_usd_per_munits=micro, validator_hotkey=self.validator_hotkey,
                path="/tinker/ask"))
            try:
                reply = self._post(f"{url}/tinker/ask", body)
            except Exception as error:  # noqa: BLE001 - asked again next round
                logger.warning("tinker ask to %s failed (%s)", url, error)
                continue
            self._asked[url] = self._now()
            if reply.get("accepted"):
                logger.info("tinker ask on %s: %.4f USD per M units", url, self.ask_usd_per_munits)
            else:
                logger.warning("tinker ask on %s refused: %s", url, reply.get("error"))

    def heartbeat(self) -> None:
        """A full miner still tells its markets it is alive (and its free space) every ``HEARTBEAT_S``."""
        if self._free_tokens() is None:
            return
        for url in self.markets:
            if self._now() - self._contacted.get(url, -1e18) < HEARTBEAT_S:
                continue
            try:
                self.lease_from(url, 0, 0.0)
            except Exception as error:  # noqa: BLE001 - the next beat retries
                logger.warning("heartbeat to %s failed (%s)", url, error)

    def poll_reveals(self) -> None:
        """Ask each market not polled within ``REVEAL_POLL_S`` which routings it wants, and reveal each one held
        in the spool (an unknown sequence is skipped)."""
        if self.routing_shape is None:
            return
        from reliquary.moe.routing import encode_routing

        for url in self._reveal_markets():
            if self._now() - self._polled.get(url, -1e18) < REVEAL_POLL_S:
                continue
            self._polled[url] = self._now()
            at = int(self._now())
            body = {"miner_hotkey": self.hotkey, "at": at}
            body["signature"] = self._sign(signing.build_requests_binding(
                hotkey=self.hotkey, at=at, validator_hotkey=self.validator_hotkey, path="/tinker/routing-requests"))
            try:
                reply = self._post(f"{url}/tinker/routing-requests", body)
            except Exception as error:  # noqa: BLE001 - polled again next round
                logger.warning("reveal requests from %s failed (%s)", url, error)
                continue
            requests = reply.get("requests") if isinstance(reply, dict) else None
            if not isinstance(requests, list):
                if requests is not None or not isinstance(reply, dict):
                    logger.warning("reveal requests from %s: malformed reply", url)
                requests = []
            for request in requests:
                try:
                    job_id, index = str(request["job_id"]), int(request["index"])
                except (KeyError, TypeError, ValueError):
                    continue
                canonical = self.spool.get(job_id, index)
                if canonical is None:
                    logger.warning("reveal of %s/%d requested: not in the spool", job_id[:12], index)
                    continue
                routing = encode_routing(canonical)
                at = int(self._now())
                reveal = {"miner_hotkey": self.hotkey, "at": at, "job_id": job_id, "index": index,
                          "routing": routing}
                reveal["signature"] = self._sign(signing.build_reveal_binding(
                    hotkey=self.hotkey, at=at, job_id=job_id, index=index, routing=routing,
                    validator_hotkey=self.validator_hotkey, path="/tinker/routing"))
                try:
                    answer = self._post(f"{url}/tinker/routing", reveal)
                except Exception as error:  # noqa: BLE001 - the market asks again until its deadline
                    logger.warning("reveal of %s/%d to %s failed (%s)", job_id[:12], index, url, error)
                    continue
                if not isinstance(answer, dict) or not answer.get("ok"):
                    logger.warning("reveal of %s/%d refused: %s", job_id[:12], index,
                                   answer.get("error") if isinstance(answer, dict) else answer)
        self.spool.prune()

    def _reveal_markets(self) -> list[str]:
        """The listed markets, then those delivered to within the spool ttl (older ones are forgotten)."""
        now = self._now()
        with self._lock:
            for url, at in list(self._delivered.items()):
                if now - at > self.spool.ttl_s:
                    del self._delivered[url]
            delivered = list(self._delivered)
        return self.markets + [url for url in delivered if url not in self.markets]

    def _held_jobs(self) -> list[dict]:
        with self._lock:
            return ([job for _, job, _, _ in self._ready] + [job for w in self._waiting.values() for _, job, _ in w]
                    + [job for _, job, _ in self._running.values()])

    def held(self) -> int:
        """Jobs held: ready, waiting for an adapter, or in the engine (from its start)."""
        return len(self._held_jobs())

    def fill(self) -> int:
        """One lease round (the lease thread): post the offer when due, then lease up to ``max_jobs`` held; jobs
        whose adapter is held are ready at once, the others wait for its fetch (started once per adapter). The
        number of jobs leased."""
        self.poll_reveals()                     # also for markets already left (a stopped order's)
        if not self.markets:
            return 0
        self.post_asks()
        jobs = self._held_jobs()
        room = self.max_jobs - len(jobs)
        if room <= 0 or sum(int(j["num_samples"]) for j in jobs) >= self.max_samples:
            self.heartbeat()
            return 0
        leased = self.lease(room, self.wait_s if not jobs else 0.0)
        self.heartbeat()                        # markets the lease round did not reach this time
        fetch: list[tuple[str, str]] = []
        for url, job in leased:
            until = job.get("lease_expires")
            if not isinstance(until, (int, float)):
                until = self._now() + LEASE_BASE_S + int(job["max_tokens"]) / LEASE_TOKENS_PER_S
            adapter = job.get("adapter")
            if adapter is None:
                self._make_ready([(url, job, until)], None)
                continue
            sha = adapter["sha256"]
            path = self.cache.cached(sha)
            if path is not None:
                self._make_ready([(url, job, until)], self._lora(sha, path))
                continue
            with self._lock:
                waiters = self._waiting.setdefault(sha, [])
                waiters.append((url, job, until))
                if len(waiters) == 1:
                    fetch.append((sha, adapter["url"]))
        for sha, adapter_url in fetch:
            self._adapters.submit(self._fetch_adapter, sha, adapter_url)
        return len(leased)

    def _make_ready(self, jobs: list[tuple[str, dict, float]], lora) -> None:
        with self._lock:
            self._ready.extend((url, job, lora, until) for url, job, until in jobs)
        self._wake.set()

    def _fetch_adapter(self, sha: str, url: str) -> None:
        try:
            lora = self._lora(sha, self.cache.get(sha, url))
        except Exception as error:  # noqa: BLE001 - its jobs are left to expire; the engine goes on
            with self._lock:
                jobs = self._waiting.pop(sha, [])
            logger.warning("adapter %s unavailable (%s); %d job(s) left to expire", sha[:12], error, len(jobs))
            return
        with self._lock:
            jobs = self._waiting.pop(sha, [])
        self._make_ready(jobs, lora)

    def pump(self) -> int:
        """One engine slice (the engine thread): start every ready job, step the engine about ``step_s`` (or wait
        that long for a job when it runs none), hand each finished job to the submitters. The jobs finished."""
        now = self._now()
        with self._lock:
            ready, self._ready = list(self._ready), deque()
            # held from here: the lease thread must not count them out while they start
            for url, job, _, until in ready:
                self._running[job["job_id"]] = (url, job, until)
        for url, job, lora, until in ready:
            if now >= until:
                logger.warning("job %s: its lease ended before it could start (adapter fetch too slow)",
                               job["job_id"])
                with self._lock:
                    self._running.pop(job["job_id"], None)
                continue
            stop = [int(t) for t in job.get("stop") or []] or self.eos_ids
            try:
                self.generator.add_group(
                    job["job_id"], list(job["prompt_tokens"]),
                    [draw_extra_args(job["nonce"], job.get("rollout_start", 0) + i, job["temperature"],
                                     job.get("draw"), job.get("draw_offset", 0))
                     for i in range(job["num_samples"])],
                    int(job["max_tokens"]), eos_ids=stop, lora_request=lora, logprobs=True,
                    **({"images": list(job["images"])} if job.get("images") else {}))
            except Exception as error:  # noqa: BLE001 - one bad job must not stop the engine
                logger.warning("job %s not started (%s); left to expire", job["job_id"], error)
                with self._lock:
                    self._running.pop(job["job_id"], None)
        if not self.generator.has_running_groups():
            self._wake.wait(self.step_s)
            self._wake.clear()
            return 0
        finished = self.generator.step_groups(self.step_s)
        self._engine_failures = 0               # the engine stepped: it is alive
        for job_id, completions in finished:
            logprobs = self.generator.take_logprobs(job_id)
            routed = self.generator.take_routing(job_id) if self.routing_shape is not None else None
            with self._lock:
                url, job, until = self._running.pop(job_id)
            stop_set = set(int(t) for t in job.get("stop") or []) or set(self.eos_ids)
            sequences = [{"tokens": list(tokens), "logprobs": list(lp),
                          "stop_reason": "stop" if tokens and tokens[-1] in stop_set else "length"}
                         for tokens, lp in zip(completions, logprobs, strict=True)]
            self._submitters.submit(self._submit_until, url, job, sequences, until, routed)
        return len(finished)

    def _commit_routing(self, job: dict, sequences: list[dict], routed: list) -> bool:
        """Spool each sequence's canonical routing and add its sha256 (and the routing on an ``"upload"`` job).
        False when one is missing or invalid: the job is not submitted."""
        from reliquary.moe.routing import (RoutingInvalid, canonical_routing, encode_routing, routing_rows,
                                           routing_sha256)

        upload = job.get("routing") == "upload"
        prompt_len = len(job["prompt_tokens"])
        if len(routed) != len(sequences):
            logger.warning("job %s: %d routings for %d sequences; not submitted", job["job_id"], len(routed),
                           len(sequences))
            return False
        canonical = []
        for i, (seq, r) in enumerate(zip(sequences, routed)):
            if r is None:
                logger.warning("job %s: no routing for sequence %d; not submitted", job["job_id"], i)
                return False
            try:
                canonical.append(canonical_routing(r, self.routing_shape,
                                                   routing_rows(prompt_len, len(seq["tokens"]))))
            except RoutingInvalid as error:
                logger.warning("job %s: sequence %d routing invalid (%s); not submitted", job["job_id"], i, error)
                return False
        for i, (seq, data) in enumerate(zip(sequences, canonical)):
            try:
                self.spool.put(job["job_id"], i, data)
            except OSError as error:
                logger.warning("job %s: routing not spooled (%s); not submitted", job["job_id"], error)
                return False
            seq["routing_sha256"] = routing_sha256(data)
            if upload:
                seq["routing"] = encode_routing(data)
        return True

    def _submit_until(self, url: str, job: dict, sequences: list[dict], until: float, routed=None) -> bool:
        """Submit, again on a network error or a proxy 5xx until the lease ends; a market's refusal is final."""
        if self.routing_shape is not None and not self._commit_routing(job, sequences, routed or []):
            return False
        tokens = sum(len(s["tokens"]) for s in sequences)
        adapter = (job.get("adapter") or {}).get("sha256", "base")[:12]
        attempt = 0
        while True:
            try:
                reply = self.submit(url, job["job_id"], sequences)
            except Exception as error:  # noqa: BLE001 - retried below
                reply = {"error": f"unreachable: {error}", "retry": True}
            retry = reply.get("retry") or str(reply.get("error", "")).startswith("HTTP 5")
            if reply.get("ok") or not retry:
                break
            delay = SUBMIT_BACKOFF_S[min(attempt, len(SUBMIT_BACKOFF_S) - 1)]
            if self._now() > until:
                break
            time.sleep(delay)
            attempt += 1
        logger.info("job %s adapter=%s T=%s samples=%d tokens=%d -> %s", job["job_id"][:12], adapter,
                    job["temperature"], len(sequences), tokens, "ok" if reply.get("ok") else "refused")
        if not reply.get("ok"):
            logger.warning("job %s refused: %s", job["job_id"], reply.get("error"))
            return False
        with self._lock:
            self.submitted += 1
            if self.routing_shape is not None:
                self._delivered[url] = self._now()
        return True

    def run(self, stop: threading.Event, *, before_lease: Callable[[], Any] = lambda: None) -> None:
        """Mine until ``stop``: leasing on a thread (``before_lease`` first in each round: the follower's market
        list), the engine on this one. A failed round or slice is logged and the miner goes on."""

        def leasing() -> None:
            while not stop.is_set():
                try:
                    before_lease()
                    leased = self.fill()
                except Exception:  # noqa: BLE001 - network, a bad market: the next round goes on
                    logger.exception("lease round failed")
                    leased = 0
                    stop.wait(5.0)
                if not leased:
                    stop.wait(IDLE_LEASE_S if self.markets else 5.0)

        thread = threading.Thread(target=leasing, name="tinker-lease", daemon=True)
        thread.start()
        try:
            while not stop.is_set():
                try:
                    self.pump()
                except Exception:  # noqa: BLE001 - a failed slice drops its jobs (left to expire), not the miner
                    self._engine_failures += 1
                    logger.exception("engine slice failed (%d in a row); dropping %d running job(s)",
                                     self._engine_failures, len(self._running))
                    with contextlib.suppress(Exception):
                        self.generator.abort_groups()
                    with self._lock:
                        self._running.clear()
                    if self._engine_failures >= ENGINE_FAILURES_TO_EXIT:
                        logger.error("the engine keeps failing: exiting so the miner is restarted")
                        raise
        finally:
            stop.set()
            thread.join(timeout=self.wait_s + 70.0)
            self._adapters.shutdown(wait=False, cancel_futures=True)
            self._submitters.shutdown(wait=True)

def _http_post(url: str, body: dict) -> dict:
    import requests

    response = requests.post(url, json=body, timeout=60)
    try:
        return response.json()
    except ValueError:
        return {"error": f"HTTP {response.status_code}"}
