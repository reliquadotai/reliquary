"""`reliquary corpus audit-executor`: a rented GPU that scores audit leases.

It holds one secret, its executor token, and pulls work over HTTPS it opens
itself: heartbeat, claim a lease, score it with the public checkpoint at the
pinned revision, post the per-item chunk comparisons. It never sees a hotkey or
a verdict, and needs no inbound port.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from collections.abc import Callable
from typing import Any

from reliquary.validator.corpus_audit_protocol import (
    AUDIT_PROTOCOL,
    AUDIT_PROTOCOL_V2,
    AUDIT_PROTOCOL_V3,
    AUDIT_PROTOCOL_V4,
    ITEM_ERROR,
    AuditLease,
)
from reliquary.validator.lease_executor import TOKEN_ENV, LeaseExecutor, serve_executor

logger = logging.getLogger(__name__)

HEARTBEAT_SECONDS = 20.0
IDLE_SECONDS = 2.0
# After a control refused v3, how long before the executor offers it again.
V3_RETRY_SECONDS = 600.0
AUDIT_PREFIX = "/corpus/internal/audit"
EVAL_AUDIT_PREFIX = "/corpus/internal/eval-audit"


# A rented pod's root disk can be a few dozen GB while its volume holds a terabyte.
VOLUME_DIR = "/workspace"
DISK_MARGIN_BYTES = 4 * 1024**3


# A pod not ready within the fleet's ready timeout (1800 s from its rent) is destroyed: the
# download plus the load onto the GPU must fit in less, the image start included.
LOAD_BUDGET_SECONDS = 1500.0
# The download rate is judged only after this long (its first seconds are metadata and setup).
DOWNLOAD_PROBE_SECONDS = 120.0

# Packed batches stay this small on a card with less free memory than this once the model is loaded:
# measured 2026-11-16, Qwen3.8-27B on an 80 GB H100 (about 26 GB free) overran at 131,072 tokens and
# peaked at 72 GB at 65,536; a single 128k-token row still fit, at 81 of 85 GB.
SMALL_CARD_FREE_BYTES = 40e9
SMALL_CARD_BATCH_TOKENS = 65536
BATCH_TOKENS_ENV = "RELIQUARY_CORPUS_AUDIT_BATCH_TOKENS"
# Fragmentation alone failed the 128k row on that card: segments that grow keep it whole.
ALLOC_CONF_ENV, ALLOC_CONF = "PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"


def batch_tokens_for(free_bytes: int | None, default: int) -> int:
    """The packed batch for a card with ``free_bytes`` left after the load (None: unknown, the default)."""
    if free_bytes is not None and free_bytes < SMALL_CARD_FREE_BYTES:
        return min(default, SMALL_CARD_BATCH_TOKENS)
    return default


def _free_cuda_bytes() -> int | None:
    import torch

    return torch.cuda.mem_get_info()[0] if torch.cuda.is_available() else None


class DiskTooSmall(RuntimeError):
    """This pod cannot hold the checkpoint: no retry here will fix it."""


class SlowDownload(RuntimeError):
    """This pod downloads the checkpoint too slowly to be ready in time: another host will."""


def _cache_dir(volume: str = VOLUME_DIR) -> str | None:
    """The pod's volume when the operator set no HF cache and it is mounted and writable; else the default."""
    import os

    if os.environ.get("HF_HUB_CACHE") or os.environ.get("HF_HOME"):
        return None
    if os.path.ismount(volume) and os.access(volume, os.W_OK):
        return os.path.join(volume, "hf", "hub")
    return None


def _check_disk(model_id: str, revision: str, cache_dir: str | None, *, info=None, free=None) -> None:
    """Raise ``DiskTooSmall`` when the checkpoint does not fit where it will be downloaded."""
    import os
    import shutil

    from huggingface_hub import HfApi, constants

    target = cache_dir or constants.HF_HUB_CACHE
    if info is None:
        info = HfApi().model_info(model_id, revision=revision, files_metadata=True, token=False)
    needed = sum(int(f.size or 0) for f in (info.siblings or ())) + DISK_MARGIN_BYTES
    if free is None:
        probe = target
        while not os.path.exists(probe):
            probe = os.path.dirname(probe) or "/"
        free = shutil.disk_usage(probe).free
    if free < needed:
        raise DiskTooSmall(f"{model_id}@{revision[:12]} needs {needed / 1e9:.0f} GB at {target}, "
                           f"{free / 1e9:.0f} GB free")


_CHECKPOINT_BYTES: dict[tuple[str, str], int] = {}


def download_progress(model_id: str, revision: str, *, cache_dir: str | None = None) -> tuple[int, int]:
    """Bytes of the checkpoint on disk so far, and its full size. Allocated blocks, not file
    lengths: a download may size its file before it writes it."""
    import os

    from huggingface_hub import HfApi, constants

    key = (model_id, revision)
    if key not in _CHECKPOINT_BYTES:
        info = HfApi().model_info(model_id, revision=revision, files_metadata=True, token=False)
        _CHECKPOINT_BYTES[key] = sum(int(f.size or 0) for f in (info.siblings or ()))
    root = os.path.join(cache_dir or _cache_dir() or constants.HF_HUB_CACHE,
                        "models--" + model_id.replace("/", "--"), "blobs")
    done = 0
    for entry in os.scandir(root) if os.path.isdir(root) else ():
        try:
            done += entry.stat(follow_symlinks=False).st_blocks * 512
        except OSError:
            continue
    return min(done, _CHECKPOINT_BYTES[key]), _CHECKPOINT_BYTES[key]


def too_slow(started: float, first: tuple[float, int], now: float, done: int, total: int, *,
             probe: float = DOWNLOAD_PROBE_SECONDS, budget: float = LOAD_BUDGET_SECONDS) -> bool:
    """Whether, at the rate measured since ``first`` (time, bytes), the download ends past the budget."""
    if now - started < probe or done >= total:
        return False
    rate = (done - first[1]) / max(now - first[0], 1e-9)
    return rate <= 0 or (now - started) + (total - done) / rate > budget


# Triton kernels run at one fixed config here: their first. Autotuning every new batch shape (rows x length) cost 5-31 s
# per shape on Qwen3.8-27B's linear-attention kernels (fla) and cut a card's throughput 2-3x, while the first config
# runs as fast once compiled (bench 2026-12-08: unseen shapes ~9,400 tok/s at once vs 366-2,153 autotuned). "1"
# keeps autotuning.
AUTOTUNE_ENV = "RELIQUARY_AUDIT_AUTOTUNE"


def pin_kernel_configs(env=None) -> bool:
    """Run every Triton autotuner, built or still to be built, at its first config (trimmed when it first runs);
    whether they are pinned. No Triton, or RELIQUARY_AUDIT_AUTOTUNE=1: nothing changes."""
    if (os.environ if env is None else env).get(AUTOTUNE_ENV) == "1":
        return False
    try:
        from triton.runtime.autotuner import Autotuner
    except ImportError:
        return False
    if not getattr(Autotuner.run, "_reliquary_pinned", False):
        tuned = Autotuner.run

        def first_config(self, *args, **kwargs):
            if len(self.configs) > 1:
                self.configs = self.configs[:1]
            return tuned(self, *args, **kwargs)

        first_config._reliquary_pinned = True
        Autotuner.run = first_config
    return True


# A card's capacity, measured once after its load, in a few seconds: a 2-row pass compiles the kernels, then a timed
# pass over CAPACITY_BATCH_TOKENS of synthetic draw rows (CAPACITY_ROW_TOKENS each, a CAPACITY_PROMPT_TOKENS prompt).
# Per-token speed is flat from ~14k tokens a pass up to a full batch (27B bench 2026-12-08: 10,499 tok/s at 8 rows,
# 10,468 at 37). The control sizes leases and cards on it: the throughput leases happen to give depends on their size and
# the round trips (2026-12-08: a 27B card measured 3,525 tok/s while ~80 % idle, ~7,500 at full load).
CAPACITY_ROW_TOKENS = 2048
CAPACITY_PROMPT_TOKENS = 256
CAPACITY_BATCH_TOKENS = 16384


def calibrate_capacity(score: Callable[[list, int], Any], *, vocab: int, batch_tokens: int,
                       clock: Callable[[], float] = time.perf_counter) -> float:
    """Completion tokens per second ``score(rows, batch_tokens)`` checks on CAPACITY_BATCH_TOKENS (at most a batch) of
    draw rows, after a 2-row pass that compiles."""
    import random

    from reliquary.corpus.draw_audit import DrawSpec

    spec = DrawSpec(randomness="ab" * 32, prompt_idx=0, checkpoint_hash="0" * 64, rollout_index=0,
                    domain="capacity")
    rng = random.Random(0)
    low = min(1000, max(0, vocab - 1))
    rows = [([rng.randrange(low, vocab) for _ in range(CAPACITY_ROW_TOKENS)], CAPACITY_PROMPT_TOKENS, None, None,
             spec) for _ in range(max(1, min(batch_tokens, CAPACITY_BATCH_TOKENS) // CAPACITY_ROW_TOKENS))]
    score(rows[:2], batch_tokens)
    start = clock()
    score(rows, batch_tokens)
    elapsed = max(clock() - start, 1e-6)
    return sum(len(tokens) - prompt for tokens, prompt, *_ in rows) / elapsed


def load_public_model(model_id: str, revision: str):
    """The checkpoint from the public HF repo at the pinned revision, with no
    credential at all (``token=False``), on the pod's volume when it has one."""
    import torch
    from huggingface_hub import snapshot_download

    from reliquary.constants import ATTN_IMPLEMENTATION
    from reliquary.shared.modeling import load_text_only_model

    cache_dir = _cache_dir()
    try:
        directory = snapshot_download(model_id, revision=revision, token=False, cache_dir=cache_dir,
                                      local_files_only=True)
    except Exception:
        _check_disk(model_id, revision, cache_dir)
        directory = snapshot_download(model_id, revision=revision, token=False, cache_dir=cache_dir)
    pin_kernel_configs()
    return load_text_only_model(
        directory, torch_dtype=torch.bfloat16, attn_implementation=ATTN_IMPLEMENTATION,
    ).to("cuda").eval()


class AuditExecutor(LeaseExecutor):
    kind = "audit executor"

    def __init__(self, *, http, executor_id: str, token: str, model_id: str | None = None,
                 model_revision: str | None = None,
                 load_model: Callable[[str, str], Any] = load_public_model,
                 progress: Callable[[str, str], tuple[int, int]] | None = None,
                 batch_tokens: int | None = None,
                 free_bytes: Callable[[], int | None] = _free_cuda_bytes,
                 heartbeat_seconds: float = HEARTBEAT_SECONDS,
                 idle_seconds: float = IDLE_SECONDS,
                 clock: Callable[[], float] = time.monotonic,
                 prefix: str = AUDIT_PREFIX) -> None:
        # The eval control serves the same protocol under its own prefix.
        super().__init__(http=http, executor_id=executor_id, token=token, prefix=prefix,
                         heartbeat_seconds=heartbeat_seconds, idle_seconds=idle_seconds,
                         clock=clock)
        self.model_id, self.model_revision = model_id, model_revision
        self._load_model = load_model
        self._progress = progress
        self._model = None
        # Sized to the card once the model is loaded, unless the caller or the operator set it.
        self._batch_sized = batch_tokens is not None or BATCH_TOKENS_ENV in os.environ
        if batch_tokens is None:
            from reliquary.validator.corpus_auditor import AUDIT_BATCH_TOKENS

            batch_tokens = AUDIT_BATCH_TOKENS
        self._batch_tokens = batch_tokens
        self._free_bytes = free_bytes
        # What it offers beyond v1 (and the corpus control's v2): 2 the draws v3 and v4, 1 v3 only, 0 neither.
        # An older control refuses a protocol it does not know: the executor steps down, and offers all again later.
        self._draws = 2
        self._draws_retry_at = 0.0
        # Completion tokens per second at full load (``calibrate_capacity``), None until measured.
        self._capacity: float | None = None

    def heartbeat_detail(self) -> dict:
        detail = {"leases": self.leases, "loaded": self._model is not None}
        if self._capacity is not None:
            detail["capacity_tokens_per_second"] = round(self._capacity)
        return detail

    async def start(self) -> None:
        """Learn the registered model from the control when not given, then load it."""
        answer = await self.heartbeat()
        if self.model_id is None or self.model_revision is None:
            self.model_id, self.model_revision = answer["model_id"], answer["model_revision"]
        elif (self.model_id, self.model_revision) != (answer["model_id"], answer["model_revision"]):
            raise RuntimeError(
                f"this executor is registered for {answer['model_id']}@{answer['model_revision']}, "
                f"not {self.model_id}@{self.model_revision}"
            )
        logger.info("audit executor %s loading %s@%s", self._executor_id, self.model_id,
                    self.model_revision)
        try:
            self._model = await self._load_heartbeating()
        except (DiskTooSmall, SlowDownload) as exc:
            # Exiting would only restart the container into the same full disk, heartbeating each time:
            # go silent instead, so the fleet sees a dead pod and replaces it on another host.
            logger.critical("audit executor %s cannot run on this pod: %s", self._executor_id, exc)
            await asyncio.Event().wait()
        if not self._batch_sized:
            free = self._free_bytes()
            self._batch_tokens = batch_tokens_for(free, self._batch_tokens)
            logger.info("audit executor %s: %s GB free after the load, batches of %d tokens",
                        self._executor_id, "?" if free is None else round(free / 1e9, 1), self._batch_tokens)
        try:
            self._capacity = await asyncio.to_thread(self._calibrate)
            logger.info("audit executor %s: capacity %.0f completion tok/s at full load", self._executor_id,
                        self._capacity)
        except Exception:
            # The control falls back to what it measures: never a reason not to serve.
            logger.exception("audit executor %s: capacity not measured", self._executor_id)

    def _calibrate(self) -> float:
        import torch

        from reliquary.protocol.toploc import MIN_CHUNK_TOKENS
        from reliquary.validator.corpus_audit import score_sequences

        def score(rows, batch_tokens):
            score_sequences(self._model, rows, chunk_tokens=MIN_CHUNK_TOKENS, topk=8, batch_tokens=batch_tokens)
            torch.cuda.synchronize()

        return calibrate_capacity(score, vocab=self._model.get_input_embeddings().num_embeddings,
                                  batch_tokens=self._batch_tokens)

    async def _load_heartbeating(self):
        """Load the model while heartbeating, so a slow 27B download is not taken for a dead pod;
        raise ``SlowDownload`` once the download cannot end within the load budget."""
        loading = asyncio.ensure_future(asyncio.to_thread(self._load_model, self.model_id, self.model_revision))
        started, first = self._clock(), None
        while True:
            done, _ = await asyncio.wait({loading}, timeout=self._heartbeat_every)
            if done:
                return loading.result()
            measured = await self._measure()
            if measured is not None:
                now = self._clock()
                first = first or (now, measured[0])
                if too_slow(started, first, now, *measured):
                    # The download thread is left running: the pod is about to be destroyed.
                    raise SlowDownload(f"{self.model_id}@{self.model_revision[:12]}: "
                                       f"{measured[0] / 1e9:.1f} of {measured[1] / 1e9:.0f} GB "
                                       f"after {now - started:.0f} s")
            try:
                await self.heartbeat()
            except Exception as exc:
                logger.warning("audit executor heartbeat failed while loading: %r", exc)

    async def _measure(self) -> tuple[int, int] | None:
        if self._progress is None:
            return None
        try:
            return await asyncio.to_thread(self._progress, self.model_id, self.model_revision)
        except Exception as exc:
            logger.warning("audit executor cannot measure its download: %r", exc)
            return None

    def _score(self, lease: AuditLease) -> list[dict]:
        from reliquary.protocol.toploc import MIN_CHUNK_TOKENS
        from reliquary.validator.corpus_audit import score_sequences

        try:
            if lease.min_chunk_tokens not in (None, MIN_CHUNK_TOKENS):
                # The floor is the scorer's own; a lease cannot move it.
                raise ValueError(f"lease chunking floor {lease.min_chunk_tokens} is not this build's")
            scores, _, _ = score_sequences(
                self._model,
                [(i.tokens, i.prompt_len, None, None if i.spans is None else [tuple(s) for s in i.spans], i.draw)
                 if i.draw is not None
                 else (i.tokens, i.prompt_len, i.proofs) if i.spans is None
                 else (i.tokens, i.prompt_len, i.proofs, [tuple(s) for s in i.spans])
                 for i in lease.items],
                chunk_tokens=lease.chunk_tokens, topk=lease.topk,
                batch_tokens=self._batch_tokens)
        except Exception as exc:
            # Ours: the batch goes back to the control, nobody is judged on it.
            logger.exception("audit executor could not score lease %s", lease.lease_id[:8])
            return [{"status": ITEM_ERROR, "chunks": [], "detail": str(exc)[:500]}
                    for _ in lease.items]
        from reliquary.validator.corpus_gpu import scores_to_wire

        return [{"status": status, "chunks": chunks, **({"draw": extra[0]} if extra else {})}
                for status, chunks, *extra in scores_to_wire(scores)]

    async def step(self) -> bool:
        """One claim; True when a lease was scored and posted."""
        await self.heartbeat_if_due()
        body = {"executor_id": self._executor_id, "model_id": self.model_id,
                "model_revision": self.model_revision}
        if self._draws < 2 and self._clock() >= self._draws_retry_at:
            self._draws = 2
        base = [AUDIT_PROTOCOL, AUDIT_PROTOCOL_V2] if self._prefix == AUDIT_PREFIX else [AUDIT_PROTOCOL]
        draws = [AUDIT_PROTOCOL_V3, AUDIT_PROTOCOL_V4][:self._draws]
        if draws or self._prefix == AUDIT_PREFIX:
            # The eval control scores v1 (pairs), v3 (forced draws) and v4 (greedy forced draws).
            body["protocols"] = base + draws
        response = await self._post(f"{self._prefix}/claim", body)
        if response.status_code == 422 and self._draws:
            # A control that predates v4 (or v3) refuses it: claim without it (at last as before v3: corpus v1+v2,
            # eval no field), and offer it again later, so an upgraded control gets it without a restart.
            logger.warning("audit control at %s does not take %s; claiming without it", self._prefix, draws[-1])
            self._draws -= 1
            self._draws_retry_at = self._clock() + V3_RETRY_SECONDS
            return await self.step()
        if response.status_code == 204:
            return False
        response.raise_for_status()
        lease = AuditLease.model_validate(response.json())
        scores = await asyncio.to_thread(self._score, lease)
        await self.post_result(lease.lease_id, {"scores": scores})
        return True


def run_audit_executor(*, control_url: str, executor_id: str, model_id: str | None = None,
                       model_revision: str | None = None, prefix: str = AUDIT_PREFIX) -> None:
    # Before the first CUDA allocation, which fixes the allocator's settings.
    os.environ.setdefault(ALLOC_CONF_ENV, ALLOC_CONF)
    serve_executor(control_url, lambda **client: AuditExecutor(
        executor_id=executor_id, model_id=model_id, model_revision=model_revision,
        progress=download_progress, prefix=prefix, **client))


__all__ = ["AuditExecutor", "DiskTooSmall", "batch_tokens_for", "SlowDownload", "TOKEN_ENV", "load_public_model", "run_audit_executor"]
