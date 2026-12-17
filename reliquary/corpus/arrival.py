"""How long a hotkey under a new order contract has to take its first lease (its arrival delay).

A card rented when its miner wins the contract must download and load the order's model first. The delay's base is
``ARRIVAL_BASE_SECONDS`` plus the model's weights at ``ARRIVAL_BYTES_PER_SECOND``: ~13 min for a 9B in bf16, ~19 min
for a 27B. It follows what the market's miners really take: twice the median of the observed delays (signature to
first lease) on that model, within ``[base, ARRIVAL_CAP_FACTOR x base]``. The cap scales with the model: a card that
needs over twice the reference time to load it holds the order's slots for nothing meanwhile.
"""
from __future__ import annotations

import logging
import os
import re
import statistics
import threading
from collections.abc import Iterable

logger = logging.getLogger(__name__)

ARRIVAL_BASE_SECONDS = 600.0           # a rented card's start: image, engine, the rest of its setup
ARRIVAL_BYTES_PER_SECOND = 100e6       # the weights' download and load
ARRIVAL_CAP_FACTOR = 2.0
ARRIVAL_MEDIAN_FACTOR = 2.0
BYTES_PER_PARAM = 2                    # bfloat16 and float16 alike
UNKNOWN_PARAMS_BILLIONS = 27.0         # a model of unknown size: a 27B's delay, the larger one on our markets
HUB_LOOKUP_ENV = "RELIQUARY_ARRIVAL_HUB_LOOKUP"   # "0": never ask the Hub (tests), the name's guess only
_MODEL_SIZE = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)[bB](?![a-zA-Z])")

_sizes: dict[tuple[str, str], int] = {}        # (repo, revision) -> its safetensors bytes, from the Hub
_asked: set[tuple[str, str]] = set()
_lock = threading.Lock()


def guessed_weight_bytes(repo: str | None) -> int:
    """A model's weights from its registry size, else read from its name (``Qwen3.5-9B``: 9e9 params x 2 bytes)."""
    from reliquary.models.registry import family_for_repo

    if (family := family_for_repo(str(repo or ""))) is not None:
        return int(family.params_b_total * 1e9 * BYTES_PER_PARAM)
    sizes = [float(m) for m in _MODEL_SIZE.findall(str(repo or "").rsplit("/", 1)[-1])]
    billions = sizes[-1] if sizes and sizes[-1] > 0 else UNKNOWN_PARAMS_BILLIONS
    return int(billions * 1e9 * BYTES_PER_PARAM)


def _hub_weight_bytes(repo: str, revision: str) -> int | None:
    try:
        from huggingface_hub import HfApi

        info = HfApi().model_info(repo, revision=revision or None, files_metadata=True)
        sizes = [f.size for f in (info.siblings or ()) if f.rfilename.endswith(".safetensors") and f.size]
        return int(sum(sizes)) or None
    except Exception:
        logger.info("arrival: the weight size of %s@%s is unknown", repo, revision, exc_info=True)
        return None


def weight_bytes(repo: str | None, revision: str | None = None, *, lookup: bool = True) -> int:
    """A model's weight bytes: the Hub's safetensors sizes once known, the name's guess until then. The Hub is asked
    once per model, on a background thread (never on a request's path)."""
    if not repo:
        return guessed_weight_bytes(None)
    key = (str(repo), str(revision or ""))
    with _lock:
        if key in _sizes:
            return _sizes[key]
        ask = lookup and os.environ.get(HUB_LOOKUP_ENV, "1") != "0" and key not in _asked
        if ask:
            _asked.add(key)
    if ask:
        def fetch() -> None:
            size = _hub_weight_bytes(*key)
            if size:
                with _lock:
                    _sizes[key] = size

        threading.Thread(target=fetch, name="arrival-weight-size", daemon=True).start()
    return guessed_weight_bytes(repo)


def base_seconds(weight: float | None) -> float:
    """``ARRIVAL_BASE_SECONDS + weight / ARRIVAL_BYTES_PER_SECOND``; a 27B's without a size."""
    size = float(weight) if weight and weight > 0 else float(guessed_weight_bytes(None))
    return ARRIVAL_BASE_SECONDS + size / ARRIVAL_BYTES_PER_SECOND


def arrival_seconds(base: float, observed: Iterable[float] = ()) -> float:
    """``clamp(max(base, 2 x median observed), base, 2 x base)``: the base before any observation."""
    delays = [float(d) for d in observed if d is not None and d >= 0]
    wanted = ARRIVAL_MEDIAN_FACTOR * statistics.median(delays) if delays else base
    return min(ARRIVAL_CAP_FACTOR * base, max(base, wanted))
