"""A miner of the Tinker markets of one base model: one vLLM engine on the base model, the adapters of every
market's customers mixed in its batches.

Loop: lease jobs from each market (``markets``, kept current by ``follow.py``) (signed, long poll, the adapters held named so warm jobs come first), fetch missing adapters (one
uncompressed tar per export, checked against its sha256, kept in an LRU cache), generate every job's sequences in ONE
engine call under the forced draw (``draw_extra_args``: the lease draw keyed by the job's nonce, at the job's
temperature), submit each job signed. A job the engine cannot serve (adapter fetch failed) is left to expire: another
miner takes it with the same nonce.
"""
from __future__ import annotations

import hashlib
import io
import logging
import os
import shutil
import tarfile
import time
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from reliquary.tinker_market import signing

logger = logging.getLogger(__name__)

DRAW = "gumbel_max"


def draw_extra_args(nonce: str, rollout_index: int, temperature: float) -> dict:
    """The vLLM ``extra_args`` of sequence ``rollout_index`` of a job: the lease draw (``protocol.rl_draw``) with
    prompt 0 and checkpoint 0, Gumbel-max at the job's temperature over the full vocabulary."""
    from reliquary.miner.vllm_generation import forced_seed_extra_args
    from reliquary.protocol.rl_draw import lease_draw_context

    return forced_seed_extra_args(**lease_draw_context(nonce, 0, 0), rollout_index=int(rollout_index), draw=DRAW,
                                  warp={"t": float(temperature), "top_k": 0, "top_p": 1.0, "min_p": 0.0})


def draw_keys(nonce: str, rollout_index: int, length: int) -> list[int]:
    """The Gumbel key of every token of that sequence: what the gateway registers and the training forward checks."""
    from reliquary.environment.forced_sampling import gumbel_key
    from reliquary.protocol.rl_draw import lease_uniforms

    return [gumbel_key(u) for u in lease_uniforms(nonce, 0, 0, int(rollout_index), int(length))]


class AdapterCache:
    """sha256 -> extracted PEFT dir, at most ``max_adapters`` on disk (least recently used evicted)."""

    def __init__(self, root: Path, *, max_adapters: int = 64,
                 fetch: Callable[[str], bytes] | None = None) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_adapters = max_adapters
        self._fetch = fetch or _http_get
        self._lru: OrderedDict[str, Path] = OrderedDict()
        self._ids: dict[str, int] = {}
        for path in sorted(self.root.iterdir()):
            if path.is_dir() and len(path.name) == 64:
                self._lru[path.name] = path

    def held(self) -> list[str]:
        return list(self._lru)

    def lora_id(self, sha256: str) -> int:
        return self._ids.setdefault(sha256, len(self._ids) + 1)

    def get(self, sha256: str, url: str) -> Path:
        if sha256 in self._lru:
            self._lru.move_to_end(sha256)
            return self._lru[sha256]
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
        final = self.root / sha256
        os.replace(tmp, final)
        self._lru[sha256] = final
        while len(self._lru) > self.max_adapters:
            old, path = self._lru.popitem(last=False)
            shutil.rmtree(path, ignore_errors=True)
        return final


def _http_get(url: str) -> bytes:
    import requests

    response = requests.get(url, timeout=120)
    response.raise_for_status()
    return response.content


class TinkerMiner:
    def __init__(self, *, hotkey: str, sign: Callable[[bytes], str], validator_hotkey: str, generator: Any,
                 cache: AdapterCache, eos_ids: list[int], market_url: str | None = None,
                 post: Callable[[str, dict], dict] | None = None, max_jobs: int = 32, wait_s: float = 15.0,
                 lora_request_class: Any = None, now: Callable[[], float] = time.time) -> None:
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

    def set_markets(self, urls: list[str]) -> None:
        """The markets to lease from (``<front>/rl/<task>``), best first."""
        self.markets = [u.rstrip("/") for u in urls]

    def _lora(self, sha256: str, path: Path):
        cls = self._lora_request_class
        if cls is None:
            from vllm.lora.request import LoRARequest as cls
        return cls(sha256[:16], self.cache.lora_id(sha256), str(path))

    def lease_from(self, url: str, max_jobs: int, wait_s: float) -> list[dict]:
        at = int(self._now())
        held = self.cache.held()
        body = {"miner_hotkey": self.hotkey, "at": at, "max_jobs": max_jobs, "adapters_held": held,
                "wait_s": wait_s}
        body["signature"] = self._sign(signing.build_lease_binding(
            hotkey=self.hotkey, at=at, max_jobs=max_jobs, adapters_held=held,
            validator_hotkey=self.validator_hotkey, path="/tinker/lease"))
        reply = self._post(f"{url}/tinker/lease", body)
        if reply.get("error"):
            if self._refused.get(url) != reply["error"]:
                logger.warning("market %s refused the lease: %s", url, reply["error"])
            self._refused[url] = reply["error"]
            return []
        self._refused.pop(url, None)
        return reply.get("jobs") or []

    def lease(self) -> list[tuple[str, dict]]:
        """Up to ``max_jobs`` jobs across the markets, best market first; only the last one asked waits for work
        (its long poll), and only when the others gave none."""
        leased: list[tuple[str, dict]] = []
        for i, url in enumerate(self.markets):
            room = self.max_jobs - len(leased)
            if room <= 0:
                break
            wait = self.wait_s if i == len(self.markets) - 1 and not leased else 0.0
            leased += [(url, job) for job in self.lease_from(url, room, wait)]
        return leased

    def submit(self, url: str, job_id: str, sequences: list[dict]) -> dict:
        at = int(self._now())
        body = {"miner_hotkey": self.hotkey, "at": at, "job_id": job_id, "sequences": sequences}
        body["signature"] = self._sign(signing.build_submit_binding(
            hotkey=self.hotkey, at=at, job_id=job_id, sequences=sequences, validator_hotkey=self.validator_hotkey,
            path="/tinker/submit"))
        return self._post(f"{url}/tinker/submit", body)

    def run_once(self) -> int:
        """One lease, generated and submitted; the number of jobs submitted."""
        if not self.markets:
            time.sleep(min(self.wait_s, 5.0))
            return 0
        ready, loras, urls = [], [], []
        for url, job in self.lease():
            adapter = job.get("adapter")
            try:
                lora = None if adapter is None else self._lora(
                    adapter["sha256"], self.cache.get(adapter["sha256"], adapter["url"]))
            except Exception as error:  # noqa: BLE001 - one bad adapter must not sink the batch
                logger.warning("job %s: adapter unavailable (%s); left to expire", job["job_id"], error)
                continue
            ready.append(job)
            loras.append(lora)
            urls.append(url)
        if not ready:
            return 0
        groups = [(job["prompt_tokens"], [draw_extra_args(job["nonce"], i, job["temperature"])
                                          for i in range(job["num_samples"])], job["max_tokens"])
                  for job in ready]
        logprobs: list = []
        stops = [list(job.get("stop") or []) or None for job in ready]
        completions = self.generator.generate_batch(groups, eos_ids=self.eos_ids, lora_requests=loras,
                                                    logprobs_out=logprobs, stop_ids_per_group=stops)
        done = 0
        for url, job, seqs, lps, stop in zip(urls, ready, completions, logprobs, stops, strict=True):
            stop_set = set(stop or self.eos_ids)
            sequences = [{"tokens": list(tokens), "logprobs": list(lp),
                          "stop_reason": "stop" if tokens and tokens[-1] in stop_set else "length"}
                         for tokens, lp in zip(seqs, lps, strict=True)]
            reply = self.submit(url, job["job_id"], sequences)
            adapter = (job.get("adapter") or {}).get("sha256", "base")[:12]
            logger.info("job %s adapter=%s T=%s samples=%d tokens=%d -> %s", job["job_id"][:12], adapter,
                        job["temperature"], len(sequences), sum(len(s["tokens"]) for s in sequences),
                        "ok" if reply.get("ok") else "refused")
            if reply.get("ok"):
                done += 1
            else:
                logger.warning("job %s refused: %s", job["job_id"], reply.get("error"))
        return done


def _http_post(url: str, body: dict) -> dict:
    import requests

    response = requests.post(url, json=body, timeout=60)
    try:
        return response.json()
    except ValueError:
        return {"error": f"HTTP {response.status_code}"}
