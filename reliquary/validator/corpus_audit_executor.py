"""`reliquary corpus audit-executor`: a rented GPU that scores audit leases.

It holds one secret, its executor token, and pulls work over HTTPS it opens
itself: heartbeat, claim a lease, score it with the public checkpoint at the
pinned revision, post the per-item chunk comparisons. It never sees a hotkey or
a verdict, and needs no inbound port.
"""

from __future__ import annotations

import asyncio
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

from reliquary.validator.corpus_audit_protocol import (
    AUDIT_PROTOCOL,
    AUDIT_PROTOCOL_V2,
    AUDIT_PROTOCOL_V3,
    AUDIT_PROTOCOL_V4,
    AUDIT_IMAGES,
    AUDIT_SPAN_DRAWS,
    ITEM_ERROR,
    AuditLease,
)
from reliquary.corpus.job import DEFAULT_DTYPE, DTYPES
from reliquary.validator.lease_executor import (
    REQUEST_TIMEOUT_SECONDS, TOKEN_ENV, LeaseExecutor, serve_executor,
)

logger = logging.getLogger(__name__)

HEARTBEAT_SECONDS = 20.0
START_RETRY_FIRST_SECONDS = 2.0     # first wait when the market is not up yet
START_RETRY_MAX_SECONDS = 60.0
START_RETRY_STATUSES = frozenset({404, 409, 502, 503, 504})   # the front: no market mapped yet, or it is down
IDLE_SECONDS = 2.0
# After a control refused v3, how long before the executor offers it again.
V3_RETRY_SECONDS = 600.0
AUDIT_PREFIX = "/corpus/internal/audit"
EVAL_AUDIT_PREFIX = "/corpus/internal/eval-audit"
BASE_MARKET_AUDIT_PREFIX = "/rl/internal/audit"
ADAPTER_FILES = frozenset({"adapter_config.json", "adapter_model.safetensors"})
MAX_ADAPTER_BYTES = 1 << 30
LOAD_TEST_TOKENS = 16
# A replay base batches only sequences up to this length: padded with a mask, attention holds rows x width^2 (a few
# 16k rows asked 35-50 GB on an H200), and a long sequence alone already fills the card.
REPLAY_BATCH_MAX_TOKENS = 4096


class AdapterCache:
    """Adapter tarballs by sha256, extracted under ``root``, the least recently used dropped past ``max_items``.
    ``fetch(url) -> bytes``; the bytes are checked against the sha before anything is extracted."""

    def __init__(self, root, fetch: Callable[[str], bytes], max_items: int = 16) -> None:
        self.root, self._fetch, self.max_items = Path(root), fetch, max_items
        self._lru: OrderedDict[str, Path] = OrderedDict()

    def path(self, sha: str, url: str) -> Path:
        if sha in self._lru and self._lru[sha].is_dir():
            self._lru.move_to_end(sha)
            return self._lru[sha]
        data = self._fetch(url)
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError(f"adapter {sha[:12]} does not match its sha256")
        target = self.root / sha
        staging = self.root / f".{sha}.tmp"
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True)
        try:
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as tar:
                names = {m.name for m in tar.getmembers()}
                if names != ADAPTER_FILES:
                    raise ValueError(f"adapter {sha[:12]} holds {sorted(names)}")
                tar.extractall(staging, filter="data")
            shutil.rmtree(target, ignore_errors=True)
            staging.rename(target)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        self._lru[sha] = target
        while len(self._lru) > self.max_items:
            _, old = self._lru.popitem(last=False)
            shutil.rmtree(old, ignore_errors=True)
        return target


def fetch_adapter(url: str) -> bytes:
    import httpx

    response = httpx.get(url, timeout=120.0, follow_redirects=True)
    response.raise_for_status()
    if len(response.content) > MAX_ADAPTER_BYTES:
        raise ValueError("adapter tarball too large")
    return response.content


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
    """Free card memory, the allocator's cache included (reserved but unallocated: ours to reuse). Read after a
    calibration, the cache alone hid ~13 GB on an H100 and kept a 9B from its second weight copy (2026-12-12)."""
    import torch

    if not torch.cuda.is_available():
        return None
    return torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()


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


IMAGES_ENV = "RELIQUARY_AUDIT_IMAGES"
""""1": the executor loads the checkpoint with its vision tower and scores items whose prompts show images
(``AUDIT_IMAGES``). Off: text only, as before."""


def images_enabled(env=None) -> bool:
    return (os.environ if env is None else env).get(IMAGES_ENV, "").strip() == "1"


def load_public_model(model_id: str, revision: str, dtype: str = "bfloat16"):
    """The checkpoint from the public HF repo at the pinned revision, with no
    credential at all (``token=False``), on the pod's volume when it has one,
    in ``dtype`` (its jobs' compute dtype, ``JobSpec.dtype``); with its vision tower
    when ``IMAGES_ENV`` is on."""
    import torch
    from huggingface_hub import snapshot_download

    from reliquary.constants import ATTN_IMPLEMENTATION
    from reliquary.shared.modeling import load_text_only_model, load_vision_model

    cache_dir = _cache_dir()
    try:
        directory = snapshot_download(model_id, revision=revision, token=False, cache_dir=cache_dir,
                                      local_files_only=True)
    except Exception:
        _check_disk(model_id, revision, cache_dir)
        directory = snapshot_download(model_id, revision=revision, token=False, cache_dir=cache_dir)
    pin_kernel_configs()
    load = load_vision_model if images_enabled() else load_text_only_model
    return load(directory, torch_dtype=getattr(torch, dtype), attn_implementation=ATTN_IMPLEMENTATION).to("cuda").eval()


def weight_bytes(model) -> int | None:
    """The bytes a loaded model's weights take on the card; None when unknown."""
    try:
        return sum(t.numel() * t.element_size()
                   for t in [*model.parameters(), *model.buffers()])
    except Exception:  # noqa: BLE001 - not a torch module: unknown
        return None


def _release_cuda() -> None:
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        logger.debug("empty_cache failed", exc_info=True)


# A job is scored only in its own dtype (``JobSpec.dtype``). An executor serves one model but may see jobs of both
# dtypes: it keeps one weight copy per dtype in demand while the card keeps SMALL_CARD_FREE_BYTES free beside them
# (a 9B on an 80 GB card holds both), else holds one and swaps (a 27B on an 80 GB card): it drains the loaded dtype,
# or swaps after SWAP_MIN_SECONDS when the other waits. It loads only between leases, never holding one, and claims
# only the dtypes it holds; a lease in a dtype it does not hold is answered as an error (requeued, nobody judged).
SWAP_MIN_SECONDS = 600.0


def _item_error(exc: Exception) -> dict:
    return {"status": ITEM_ERROR, "chunks": [], "detail": str(exc)[:500]}


class AuditExecutor(LeaseExecutor):
    kind = "audit executor"

    def __init__(self, *, http, executor_id: str, token: str, model_id: str | None = None,
                 model_revision: str | None = None,
                 load_model: Callable[..., Any] = load_public_model,
                 progress: Callable[[str, str], tuple[int, int]] | None = None,
                 batch_tokens: int | None = None,
                 free_bytes: Callable[[], int | None] = _free_cuda_bytes,
                 model_bytes: Callable[[Any], int | None] = weight_bytes,
                 heartbeat_seconds: float = HEARTBEAT_SECONDS,
                 idle_seconds: float = IDLE_SECONDS,
                 clock: Callable[[], float] = time.monotonic,
                 prefix: str = AUDIT_PREFIX,
                 base_market: bool = False, admin_url: str | None = None,
                 adapters: AdapterCache | None = None, attach: Callable[..., Callable[[], None]] | None = None,
                 replay_for: Callable[[Any], Any] | None = None, routing_shape=None) -> None:
        # The eval control serves the same protocol under its own prefix.
        super().__init__(http=http, executor_id=executor_id, token=token, prefix=prefix,
                         heartbeat_seconds=heartbeat_seconds, idle_seconds=idle_seconds,
                         clock=clock)
        self.model_id, self.model_revision = model_id, model_revision
        self._load_model = load_model
        # A base market's executor: items may carry an adapter and, on a replay base, the miner's routing;
        # ``admin_url`` takes the adapters' load-test verdicts.
        self._base_market, self._admin_url = base_market, admin_url
        self._name_base()
        self._adapters, self._attach, self._replay_for = adapters, attach, replay_for
        self._routing_shape = routing_shape
        self._progress = progress
        self._model_bytes = model_bytes
        # dtype -> its loaded weights (``SWAP_MIN_SECONDS``); when the last load happened.
        self._models: dict[str, Any] = {}
        self._loaded_at = float("-inf")
        # The control's demand per dtype on this model (its heartbeat answer's ``dtypes``: waiting batches).
        self._demand: dict[str, int] = {}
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
        self._spans = True                      # a base market's executor tags its claims: it scores span draws
        self._images = images_enabled()         # ... and, holding the vision tower, images
        self._images_refused = False            # by a control that does not know the tag, until it is offered again
        self._draws_retry_at = 0.0
        # Completion tokens per second at full load (``calibrate_capacity``), per dtype measured.
        self._capacities: dict[str, float] = {}

    @property
    def _model(self):
        """The bfloat16 weights, else the one dtype loaded (None: nothing loaded)."""
        if DEFAULT_DTYPE in self._models:
            return self._models[DEFAULT_DTYPE]
        return next(iter(self._models.values()), None)

    @_model.setter
    def _model(self, model) -> None:
        self._models = {} if model is None else {DEFAULT_DTYPE: model}

    @property
    def _capacity(self) -> float | None:
        """The capacity of the bfloat16 weights, else of the dtype measured."""
        if DEFAULT_DTYPE in self._capacities:
            return self._capacities[DEFAULT_DTYPE]
        return next(iter(self._capacities.values()), None)

    def heartbeat_detail(self) -> dict:
        detail = {"leases": self.leases, "loaded": any(m is not None for m in self._models.values())}
        if self._models and set(self._models) != {DEFAULT_DTYPE}:
            detail["loaded_dtypes"] = ",".join(sorted(self._models))
        if self._capacity is not None:
            detail["capacity_tokens_per_second"] = round(self._capacity)
        if set(self._capacities) - {DEFAULT_DTYPE}:
            # Each dtype at the speed it was measured at.
            detail.update({f"capacity_tokens_per_second_{d}": round(c) for d, c in self._capacities.items()})
        return detail

    async def heartbeat(self) -> dict:
        answer = await super().heartbeat()
        demand = answer.get("dtypes") if isinstance(answer, dict) else None
        if isinstance(demand, dict):
            self._demand = {d: int(n) for d, n in demand.items()
                            if d in DTYPES and isinstance(n, int) and not isinstance(n, bool)}
        return answer

    def _first_dtype(self) -> str:
        """The dtype loaded first: bfloat16 unless the control serves this model only in another one."""
        if not self._demand or DEFAULT_DTYPE in self._demand:
            return DEFAULT_DTYPE
        return max(sorted(self._demand), key=lambda d: self._demand[d])

    def _load_dtype(self, dtype: str):
        """``load_model(model_id, revision)`` for bfloat16 (as an older loader takes it), with the dtype otherwise."""
        if dtype == DEFAULT_DTYPE:
            return self._load_model(self.model_id, self.model_revision)
        return self._load_model(self.model_id, self.model_revision, dtype)

    def _room_for_another(self) -> bool:
        """Whether one more weight copy leaves the card SMALL_CARD_FREE_BYTES free (unknown: no)."""
        free = self._free_bytes()
        sizes = [self._model_bytes(m) for m in self._models.values()]
        if free is None or not sizes or any(size is None for size in sizes):
            return False
        return free - max(sizes) >= SMALL_CARD_FREE_BYTES

    def _wanted_dtype(self) -> str | None:
        """A dtype the control serves this model in that this executor does not hold, the most waited first."""
        missing = [d for d in self._demand if d not in self._models]
        if not missing:
            return None
        return max(sorted(missing), key=lambda d: self._demand[d])

    async def _balance_dtypes(self) -> bool:
        """Between leases: load a dtype in demand it does not hold, beside the others when the card has room, else
        in place of the one it holds once that one is drained (or held SWAP_MIN_SECONDS while the other waits).
        True when the weights changed."""
        if not self._models:
            if self._loaded_at == float("-inf"):
                return False                    # not started
            # A swap whose load failed: load again (the run loop backed off).
            await self._load_into(self._wanted_dtype() or self._first_dtype())
            return True
        wanted = self._wanted_dtype()
        if wanted is None:
            return False
        if not self._room_for_another():
            waiting = self._demand.get(wanted, 0)
            held = {d: self._demand.get(d, 0) for d in self._models}
            drained = all(n == 0 for n in held.values())
            unserved = all(d not in self._demand for d in self._models)
            overdue = waiting > 0 and self._clock() - self._loaded_at >= SWAP_MIN_SECONDS
            if not (unserved or (waiting > 0 and (drained or overdue))):
                return False
            logger.info("audit executor %s: swapping %s for %s weights (%s)", self._executor_id,
                        ",".join(sorted(self._models)), wanted, held)
            self._models = {}
            _release_cuda()
        else:
            logger.info("audit executor %s: loading %s weights beside %s", self._executor_id, wanted,
                        ",".join(sorted(self._models)))
        await self._load_into(wanted)
        return True

    async def _load_into(self, dtype: str) -> None:
        self._models[dtype] = await self._load_heartbeating(dtype)
        self._loaded_at = self._clock()
        if not self._batch_sized:
            free = self._free_bytes()
            self._batch_tokens = batch_tokens_for(free, self._batch_tokens)
            logger.info("audit executor %s: %s GB free after the %s load, batches of %d tokens",
                        self._executor_id, "?" if free is None else round(free / 1e9, 1), dtype,
                        self._batch_tokens)
        try:
            self._capacities[dtype] = await asyncio.to_thread(self._calibrate, dtype)
            logger.info("audit executor %s: capacity %.0f completion tok/s at full load in %s", self._executor_id,
                        self._capacities[dtype], dtype)
        except Exception:
            # The control falls back to what it measures: never a reason not to serve.
            logger.exception("audit executor %s: capacity not measured in %s", self._executor_id, dtype)

    def _name_base(self) -> None:
        # The front relays the base market's routes by this header: model@revision when known.
        if self._base_market and self.model_id:
            self._headers["X-Reliquary-Base"] = (f"{self.model_id}@{self.model_revision}" if self.model_revision
                                                 else self.model_id)

    async def _first_heartbeat(self) -> dict:
        """The first heartbeat, retried with capped exponential backoff while the market is not up: unreachable, or
        not up behind the front (404/409 no base mapped yet, 502/503/504 the market down or starting)."""
        import httpx

        wait = START_RETRY_FIRST_SECONDS
        while True:
            try:
                return await self.heartbeat()
            except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                if (isinstance(exc, httpx.HTTPStatusError)
                        and exc.response.status_code not in START_RETRY_STATUSES):
                    raise
                logger.warning("audit executor %s: market not reachable (%r); retrying in %.0f s",
                               self._executor_id, exc, wait)
                await asyncio.sleep(wait)
                wait = min(wait * 2, START_RETRY_MAX_SECONDS)

    async def start(self) -> None:
        """Learn the registered model from the control when not given, then load it."""
        answer = await self._first_heartbeat()
        if self.model_id is None or self.model_revision is None:
            self.model_id, self.model_revision = answer["model_id"], answer["model_revision"]
            self._name_base()
        elif (self.model_id, self.model_revision) != (answer["model_id"], answer["model_revision"]):
            raise RuntimeError(
                f"this executor is registered for {answer['model_id']}@{answer['model_revision']}, "
                f"not {self.model_id}@{self.model_revision}"
            )
        dtype = self._first_dtype()
        logger.info("audit executor %s loading %s@%s in %s", self._executor_id, self.model_id,
                    self.model_revision, dtype)
        try:
            await self._load_into(dtype)
        except (DiskTooSmall, SlowDownload) as exc:
            # Exiting would only restart the container into the same full disk, heartbeating each time:
            # go silent instead, so the fleet sees a dead pod and replaces it on another host.
            logger.critical("audit executor %s cannot run on this pod: %s", self._executor_id, exc)
            await asyncio.Event().wait()

    def _calibrate(self, dtype: str = DEFAULT_DTYPE) -> float:
        import torch

        from reliquary.protocol.toploc import MIN_CHUNK_TOKENS
        from reliquary.validator.corpus_audit import score_sequences

        model = self._models[dtype]

        def score(rows, batch_tokens):
            score_sequences(model, rows, chunk_tokens=MIN_CHUNK_TOKENS, topk=8, batch_tokens=batch_tokens)
            torch.cuda.synchronize()

        return calibrate_capacity(score, vocab=model.get_input_embeddings().num_embeddings,
                                  batch_tokens=self._batch_tokens)

    async def _load_heartbeating(self, dtype: str = DEFAULT_DTYPE):
        """Load the model while heartbeating, so a slow 27B download is not taken for a dead pod;
        raise ``SlowDownload`` once the download cannot end within the load budget."""
        loading = asyncio.ensure_future(asyncio.to_thread(self._load_dtype, dtype))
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

    def _replay(self, model):
        """The router replay of a replay base (a base market's executor only), else None."""
        if not self._base_market:
            return None
        if self._routing_shape is None:
            from reliquary.models.registry import family_for_repo
            from reliquary.moe.routing import routing_shape

            family = family_for_repo(self.model_id)
            shape = None if family is None else routing_shape(family)
            if shape is None:
                self._routing_shape = False
                return None
            self._routing_shape, self._inv_epsilon = shape, family.moe_audit.inv_epsilon
        if self._routing_shape is False:
            return None
        if self._replay_for is not None:
            return self._replay_for(model)
        from reliquary.moe.replay import RouterReplay

        return RouterReplay(model, inv_epsilon=self._inv_epsilon)

    def _adapter_dir(self, adapter: dict) -> Path:
        if self._adapters is None:
            raise ValueError("this executor takes no adapters")
        return self._adapters.path(adapter["sha256"], adapter["url"])

    def _attach_lora(self, model, adapter: dict | None) -> Callable[[], None]:
        if adapter is None:
            return lambda: None
        attach = self._attach
        if attach is None:
            from reliquary.lora.apply import attach_lora as attach
        return attach(model, self._adapter_dir(adapter))

    @staticmethod
    def _row(i) -> tuple:
        if i.span_draws is not None:            # an episode: each span under its own draw
            return (i.tokens, i.prompt_len, None, [tuple(s) for s in i.spans], list(i.span_draws))
        return ((i.tokens, i.prompt_len, None, None if i.spans is None else [tuple(s) for s in i.spans], i.draw)
                if i.draw is not None
                else (i.tokens, i.prompt_len, i.proofs) if i.spans is None
                else (i.tokens, i.prompt_len, i.proofs, [tuple(s) for s in i.spans]))

    def _score_group(self, model, lease: AuditLease, items: list) -> list[dict]:
        """One adapter's items, scored with it attached (and each item under its own routing on a replay base). An
        episode's item (span draws) scores each span under its draw: ``span_draws`` (and ``span_routing``) in span
        order."""
        from reliquary.validator.corpus_audit import score_sequences
        from reliquary.validator.corpus_gpu import scores_to_wire

        def wire(scores) -> list[dict]:
            return [{"status": status, "chunks": chunks,
                     **({"span_draws" if isinstance(extra[0], list) else "draw": extra[0]} if extra else {})}
                    for status, chunks, *extra in scores_to_wire(scores)]

        def score(rows):
            scores, _, _ = score_sequences(model, rows, chunk_tokens=lease.chunk_tokens, topk=lease.topk,
                                           batch_tokens=self._batch_tokens)
            return scores

        def score_one(i):
            """One item; with images, through the whole multimodal model (``corpus_audit.vision``)."""
            if not i.images:
                return wire(score([self._row(i)]))
            from reliquary.shared.modeling import VISION_AUDIT_MARK
            from reliquary.shared.vision_inputs import commit_vision
            from reliquary.validator.corpus_audit import vision

            if not getattr(model, VISION_AUDIT_MARK, False):       # a text model takes pixel values and ignores them
                raise ValueError("an item with images on a model loaded without its vision tower")
            inputs = commit_vision({"tokens": list(i.tokens), "images": list(i.images)}, model,
                                   device=next(model.parameters()).device)
            with vision(inputs):
                return wire(score([self._row(i)]))

        detach = self._attach_lora(model, items[0].adapter)
        try:
            replay = self._replay(model)
            if replay is None:
                if not any(i.images for i in items):
                    return wire(score([self._row(i) for i in items]))
                out = []
                for i in items:          # a sequence with images is forwarded alone
                    try:
                        [scored] = score_one(i)
                        out.append(scored)
                    except Exception as exc:  # noqa: BLE001 - this item only
                        logger.warning("audit executor: item with images not scored: %r", exc)
                        out.append(_item_error(exc))
                return out
            from reliquary.moe.routing import decode_routing

            shape = self._routing_shape

            def canonical_of(i) -> bytes:
                if i.routing is None:
                    raise ValueError("a replay base's item without routing")
                rows = len(i.tokens) - 1
                return decode_routing(i.routing, shape, rows, max_bytes=rows * shape.layers * shape.top_k)

            def one(i) -> dict:
                """One sequence per forward, under its own routing (an episode's spans, images, or a batch's fallback)."""
                try:
                    replay.set(canonical_of(i), len(i.tokens) - 1, i.prompt_len)
                    [scored] = score_one(i)
                    if scored["status"] == "ok":
                        over, cells = replay.stats()
                        scored["routing"] = {"cells_over": over, "cells": cells}
                        if i.span_draws is not None:        # each turn's rows: its own miner's statistic
                            scored["span_routing"] = [
                                dict(zip(("cells_over", "cells"), replay.stats_between(a - 1, b - 1)))
                                for a, b in i.spans]
                    return scored
                except Exception as exc:  # noqa: BLE001 - this item only
                    logger.warning("audit executor: item not replayed: %r", exc)
                    return _item_error(exc)
                finally:
                    replay.clear()

            out: list[dict | None] = [None] * len(items)
            batched: list[tuple[int, bytes]] = []       # single-turn items: packed into forwards like any base's
            seen: set[tuple] = set()
            for n, i in enumerate(items):
                key = tuple(i.tokens)
                if (i.spans is not None or i.images or not hasattr(replay, "set_many") or key in seen
                        or len(i.tokens) > REPLAY_BATCH_MAX_TOKENS):
                    continue
                try:
                    batched.append((n, canonical_of(i)))
                    seen.add(key)
                except Exception as exc:  # noqa: BLE001 - this item only
                    logger.warning("audit executor: item not replayed: %r", exc)
                    out[n] = _item_error(exc)
            with replay:
                if batched:
                    try:
                        replay.set_many([(items[n].tokens, c, len(items[n].tokens) - 1, items[n].prompt_len)
                                         for n, c in batched])
                        scored = wire(score([self._row(items[n]) for n, _ in batched]))
                        for j, ((n, _), s) in enumerate(zip(batched, scored)):
                            if s["status"] == "ok":
                                over, cells = replay.stats_of(j)
                                s["routing"] = {"cells_over": over, "cells": cells}
                            out[n] = s
                    except Exception as exc:  # noqa: BLE001 - scored again one by one
                        logger.warning("audit executor: batched replay of %d items failed, one by one: %r",
                                       len(batched), exc)
                    finally:
                        replay.clear()
                for n, i in enumerate(items):
                    if out[n] is None:
                        out[n] = one(i)
            return out
        finally:
            detach()

    def _score(self, lease: AuditLease) -> list[dict]:
        from reliquary.protocol.toploc import MIN_CHUNK_TOKENS

        try:
            if lease.min_chunk_tokens not in (None, MIN_CHUNK_TOKENS):
                # The floor is the scorer's own; a lease cannot move it.
                raise ValueError(f"lease chunking floor {lease.min_chunk_tokens} is not this build's")
            dtype = lease.dtype or DEFAULT_DTYPE
            model = self._models.get(dtype)
            if model is None:
                # Never scored in another dtype: the batch goes back to the control.
                raise ValueError(f"lease is in {dtype}, this executor holds {sorted(self._models) or 'nothing'}")
            groups: dict[str | None, list[int]] = {}
            for n, item in enumerate(lease.items):
                groups.setdefault(item.adapter["sha256"] if item.adapter else None, []).append(n)
            out: list[dict | None] = [None] * len(lease.items)
            for indexes in groups.values():
                items = [lease.items[n] for n in indexes]
                try:
                    wire = self._score_group(model, lease, items)
                except Exception as exc:
                    logger.exception("audit executor could not score a group of lease %s", lease.lease_id[:8])
                    wire = [_item_error(exc) for _ in items]
                for n, w in zip(indexes, wire):
                    out[n] = w
            return out
        except Exception as exc:
            # Ours: the batch goes back to the control, nobody is judged on it.
            logger.exception("audit executor could not score lease %s", lease.lease_id[:8])
            return [_item_error(exc) for _ in lease.items]

    def _load_test(self, lease: AuditLease) -> tuple[str, bool, str | None]:
        """Attach the lease's adapter and run one forward on a short prompt: (sha, ok, detail)."""
        item = lease.items[0]
        sha = (item.adapter or {}).get("sha256", "")
        try:
            import torch

            if not self._base_market or item.adapter is None:
                raise ValueError("a load test needs a base market and an adapter")
            model = self._models.get(lease.dtype or DEFAULT_DTYPE) or self._model
            if model is None:
                raise ValueError("no weights loaded")
            detach = self._attach_lora(model, item.adapter)
            try:
                device = next(model.parameters()).device
                ids = torch.tensor([item.tokens[:LOAD_TEST_TOKENS]], dtype=torch.long, device=device)
                with torch.no_grad():
                    model(input_ids=ids)
            finally:
                detach()
            return sha, True, None
        except Exception as exc:  # noqa: BLE001 - the adapter's fault or ours, said to the admin
            logger.warning("load test of adapter %s failed: %r", sha[:12], exc)
            return sha, False, f"{type(exc).__name__}: {exc}"[:500]

    async def _report_load_test(self, sha: str, ok: bool, detail: str | None) -> None:
        if not sha:
            return
        if not self._admin_url:
            logger.warning("load test of adapter %s: no --admin-url, not reported", sha[:12])
            return
        body = {"ok": ok, **({"detail": detail} if detail else {})}
        response = await self._http.post(f"{self._admin_url.rstrip('/')}/admin/v1/adapters/{sha}/load-test",
                                         json=body, headers=self._headers, timeout=REQUEST_TIMEOUT_SECONDS)
        response.raise_for_status()

    async def step(self) -> bool:
        """One claim; True when a lease was scored and posted."""
        await self.heartbeat_if_due()
        if await self._balance_dtypes():
            await self.heartbeat()
        body = {"executor_id": self._executor_id, "model_id": self.model_id,
                "model_revision": self.model_revision}
        if self._models and set(self._models) != {DEFAULT_DTYPE}:
            # The dtypes it holds; left out when only bfloat16, so an older control takes the claim as before.
            body["dtypes"] = sorted(self._models)
        if (self._draws < 2 or not self._spans or self._images_refused) and self._clock() >= self._draws_retry_at:
            self._draws, self._spans, self._images_refused = 2, True, False
        base = [AUDIT_PROTOCOL, AUDIT_PROTOCOL_V2] if self._prefix == AUDIT_PREFIX else [AUDIT_PROTOCOL]
        draws = [AUDIT_PROTOCOL_V3, AUDIT_PROTOCOL_V4][:self._draws]
        spans = [AUDIT_SPAN_DRAWS] if self._base_market and self._spans and draws else []
        if spans and self._images and not self._images_refused:
            spans.append(AUDIT_IMAGES)
        if draws or self._prefix == AUDIT_PREFIX:
            # The eval control scores v1 (pairs), v3 (forced draws) and v4 (greedy forced draws).
            body["protocols"] = base + draws + spans
        response = await self._post(f"{self._prefix}/claim", body)
        if response.status_code == 422 and (spans or self._draws):
            # A control that predates the span tag, v4 or v3 refuses it: claim without it, newest first (at last as
            # before v3: corpus v1+v2, eval no field), and offer it again later, so an upgraded control gets it
            # without a restart.
            dropped = spans[-1] if spans else draws[-1]
            logger.warning("audit control at %s does not take %s; claiming without it", self._prefix, dropped)
            if dropped == AUDIT_IMAGES:
                self._images_refused = True
            elif spans:
                self._spans = False
            else:
                self._draws -= 1
            self._draws_retry_at = self._clock() + V3_RETRY_SECONDS
            return await self.step()
        if response.status_code == 204:
            return False
        response.raise_for_status()
        lease = AuditLease.model_validate(response.json())
        if lease.items and lease.items[0].load_test:
            sha, ok, detail = await asyncio.to_thread(self._load_test, lease)
            await self._report_load_test(sha, ok, detail)
            scores = [{"status": "ok" if ok else ITEM_ERROR, "chunks": []}]
        else:
            scores = await asyncio.to_thread(self._score, lease)
        await self.post_result(lease.lease_id, {"scores": scores})
        return True


def run_audit_executor(*, control_url: str, executor_id: str, model_id: str | None = None,
                       model_revision: str | None = None, prefix: str = AUDIT_PREFIX,
                       base_market: bool = False, admin_url: str | None = None,
                       adapter_dir: str | None = None) -> None:
    # Before the first CUDA allocation, which fixes the allocator's settings.
    os.environ.setdefault(ALLOC_CONF_ENV, ALLOC_CONF)
    market = {}
    if base_market:
        root = adapter_dir or os.path.join(VOLUME_DIR if os.path.isdir(VOLUME_DIR) else "/var/tmp", "adapters")
        market = {"base_market": True, "admin_url": admin_url, "adapters": AdapterCache(root, fetch_adapter)}
    serve_executor(control_url, lambda **client: AuditExecutor(
        executor_id=executor_id, model_id=model_id, model_revision=model_revision,
        progress=download_progress, prefix=prefix, **market, **client))


__all__ = ["AdapterCache", "AuditExecutor", "BASE_MARKET_AUDIT_PREFIX", "DiskTooSmall", "batch_tokens_for", "SlowDownload", "TOKEN_ENV", "load_public_model", "run_audit_executor"]
