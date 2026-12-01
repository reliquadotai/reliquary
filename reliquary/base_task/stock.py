"""Build the base task's prompt stock: filtered, deduplicated, weighted shards.

Each row of each source becomes a normalised prompt, then must pass, in order:
WildChat's PII and secret filter, the 13-gram overlap with our eval sets, the exact
dedup (sha256 of the case- and space-folded text) and the near dedup (MinHash, 128
permutations, Jaccard >= 0.8). Filters run before the dedup indexes see a row, so a
dropped row never shadows a clean copy of it. First occurrence wins, in table order.

The kept prompts are sampled to the domain weights (a short domain gives all its rows
and its missing share is spread over the others by weight), shuffled, split by verifiability (a
reference answer or tests: n = 4; none: n = 1) and written as eval sets of at most
``shard_size`` prompts. References go to ``grading.jsonl`` only, never to miners.
Verifiable math and science prompts, multiple choice aside, end with the math environment's
final-answer instruction (``answer_instruction``).
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import random
import re
import time
import unicodedata
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

from reliquary.base_task.sources import (
    DOMAIN_WEIGHTS,
    SOURCES,
    StockSource,
    check_sources,
    row_licence_refused,
    stream_hf_rows,
)

logger = logging.getLogger(__name__)

MANIFEST_SCHEMA = "reliquary/base-stock/v1"
MAX_SHARD_SIZE = 200_000
# A shard card's source kind: only the base order draws from such a set (the admin checks it).
BASE_STOCK_SOURCE_KIND = "base_stock"
BASE_STOCK_ONLY = "a base stock shard is drawn only by the base order (pricing base)"


def is_base_stock_set(card) -> bool:
    """A set card of a base stock shard."""
    return isinstance(card, dict) and card.get("source_kind") == BASE_STOCK_SOURCE_KIND
VERIFIABLE_N, OPEN_N = 4, 1
EVAL_NGRAM = 13
MINHASH_PERMS, NEAR_JACCARD, SHINGLE = 128, 0.8, 3

PII_PATTERNS: tuple[re.Pattern, ...] = tuple(re.compile(p) for p in (
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",                    # email
    r"(?<![\w+])(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)[\s.-]?|\d{2,4}[\s.-])"
    r"\d{3,4}[\s.-]\d{3,4}(?!\w)",                                         # phone
    r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}",                                  # OpenAI
    r"\bsk_live_[A-Za-z0-9]{20,}",                                         # Stripe
    r"\bAKIA[0-9A-Z]{16}\b",                                               # AWS
    r"\bgh[pousr]_[A-Za-z0-9]{36,}",                                       # GitHub
    r"\bgithub_pat_[A-Za-z0-9_]{22,}",
    r"\bAIza[0-9A-Za-z_-]{35}",                                            # Google
    r"\bxox[abposr]-[A-Za-z0-9-]{10,}",                                    # Slack
    r"\bhf_[A-Za-z0-9]{30,}",                                              # Hugging Face
    r"\bBearer\s+[A-Za-z0-9._~+/-]{20,}",
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
))
_WORD = re.compile(r"\w+")


class ShardCard(TypedDict):
    set_id: str
    prompt_source: str
    count: int
    n: int
    domains: dict[str, int]


@dataclass(frozen=True)
class _Prompt:
    text: str
    source: StockSource
    index: int
    reference: dict | None


def normalise(text: str) -> str:
    """NFKC, Unix line ends, no surrounding blank space: the text miners get."""
    return unicodedata.normalize("NFKC", text).replace("\r\n", "\n").replace("\r", "\n").strip()


def exact_key(text: str) -> str:
    return hashlib.sha256(" ".join(text.casefold().split()).encode()).hexdigest()


def _words(text: str) -> list[str]:
    return _WORD.findall(text.casefold())


def _ngram_hashes(words: Sequence[str], n: int) -> set[int]:
    return {hash(tuple(words[i:i + n])) for i in range(len(words) - n + 1)}


def has_pii(text: str) -> bool:
    return any(pattern.search(text) for pattern in PII_PATTERNS)


class _EvalOverlap:
    """Every 13-gram (and every whole user turn) of the eval sets under a directory."""

    def __init__(self, root: Path) -> None:
        files = sorted(Path(root).rglob("prompts.jsonl"))
        if not files:
            raise ValueError(f"no eval set (prompts.jsonl) under {root}")
        self.grams: set[int] = set()
        self.prompts: set[str] = set()
        self.files = []
        self.without_ngrams: list[str] = []      # eval sets that guard nothing by 13-gram (no user turn)
        for path in files:
            body = path.read_bytes()
            name = str(path.relative_to(root))
            self.files.append({"path": name, "sha256": hashlib.sha256(body).hexdigest()})
            grams: set[int] = set()
            for line in body.splitlines():
                # User turns only: a shared system prompt is not contamination.
                for message in json.loads(line).get("messages") or ():
                    if not isinstance(message, Mapping) or message.get("role") != "user":
                        continue
                    content = message.get("content")
                    if isinstance(content, str) and content:
                        self.prompts.add(exact_key(content))
                        grams |= _ngram_hashes(_words(content), EVAL_NGRAM)
            if not grams:
                self.without_ngrams.append(name)
                logger.warning("eval set %s gives no 13-gram (no user turn of 13 words): it guards nothing", name)
            self.grams |= grams

    def overlaps(self, text: str) -> bool:
        if exact_key(text) in self.prompts:
            return True
        return not self.grams.isdisjoint(_ngram_hashes(_words(text), EVAL_NGRAM))


class _NearDuplicates:
    def __init__(self) -> None:
        from datasketch import MinHash, MinHashLSH  # the `stock` extra

        self._minhash = MinHash
        self._lsh = MinHashLSH(threshold=NEAR_JACCARD, num_perm=MINHASH_PERMS)
        self._count = 0
        # One permutation table for all signatures (building it is most of a MinHash's cost).
        template = MinHash(num_perm=MINHASH_PERMS)
        self._reuse = {"permutations": template.permutations}
        if getattr(template, "scheme", None) is not None:  # datasketch >= 2.0 asks for it
            self._reuse["scheme"] = template.scheme

    def seen(self, text: str) -> bool:
        """Whether a kept prompt is near ``text``; if not, ``text`` is kept."""
        words = _words(text)
        shingles = ({" ".join(words[i:i + SHINGLE]) for i in range(len(words) - SHINGLE + 1)}
                    or set(words) or {text})
        signature = self._minhash(num_perm=MINHASH_PERMS, **self._reuse)
        signature.update_batch([shingle.encode() for shingle in sorted(shingles)])
        if self._lsh.query(signature):
            return True
        self._lsh.insert(str(self._count), signature)
        self._count += 1
        return False


def _apportion(total: int, weights: Mapping[str, float]) -> dict[str, int]:
    """``total`` split by ``weights`` (largest remainder, ties in key order)."""
    mass = sum(weights.values())
    exact = {k: total * w / mass for k, w in weights.items()} if mass > 0 else dict.fromkeys(weights, 0)
    shares = {k: math.floor(v) for k, v in exact.items()}
    order = sorted(weights, key=lambda k: -(exact[k] - shares[k]))
    for k in order[:total - sum(shares.values())]:
        shares[k] += 1
    return shares


def _fill(target: int, weights: Mapping[str, float], available: Mapping[str, int]) -> dict[str, int]:
    """``target`` split by ``weights``; a source short of its share gives all it has and
    the rest goes to the others."""
    take, rest, left = {}, dict(weights), target
    while rest:
        shares = _apportion(left, rest)
        short = [k for k in rest if shares[k] >= available[k]]
        if not short:
            take.update(shares)
            break
        for k in short:
            take[k] = available[k]
            left -= available[k]
            del rest[k]
    return take


def _check_weights(sources: Sequence[StockSource], domain_weights: Mapping[str, float]) -> None:
    if abs(sum(domain_weights.values()) - 1) > 1e-6:
        raise ValueError("the domain weights must sum to 1")
    by_domain: dict[str, float] = {}
    for source in sources:
        if source.domain not in domain_weights:
            raise ValueError(f"{source.name!r}: domain {source.domain!r} has no weight")
        by_domain[source.domain] = by_domain.get(source.domain, 0.0) + source.weight
    for domain in domain_weights:
        if domain not in by_domain:
            raise ValueError(f"domain {domain!r} has no source")
        if abs(by_domain[domain] - 1) > 1e-6:
            raise ValueError(f"the source weights of domain {domain!r} must sum to 1")
    names = [source.name for source in sources]
    if len(names) != len(set(names)):
        raise ValueError("two sources share a name")


def _collect(sources, open_rows, overlap: _EvalOverlap, dropped: dict[str, int]):
    exact: set[str] = set()
    near = _NearDuplicates()
    kept: dict[str, list[_Prompt]] = {source.name: [] for source in sources}
    for source in sources:
        for index, row in enumerate(open_rows(source)):
            if row_licence_refused(row):
                dropped["row_licence"] += 1
                continue
            converted = source.row_to_prompt(row)
            text = normalise(converted[0]) if converted and isinstance(converted[0], str) else ""
            if not text:
                dropped["unusable"] += 1
                continue
            if source.pii_filter and has_pii(text):
                dropped["pii"] += 1
                continue
            if overlap.overlaps(text):
                dropped["eval_overlap"] += 1
                continue
            key = exact_key(text)
            if key in exact:
                dropped["exact_duplicate"] += 1
                continue
            if near.seen(text):
                dropped["near_duplicate"] += 1
                continue
            exact.add(key)
            reference = converted[1] if source.verifiable else None
            kept[source.name].append(_Prompt(text, source, index, reference or None))
    return kept


def _sample(sources, kept, total: int, domain_weights, rng: random.Random) -> list[_Prompt]:
    available = {d: sum(len(kept[s.name]) for s in sources if s.domain == d) for d in domain_weights}
    # A short domain gives all it has; its missing share goes to the others in
    # proportion to their weights (ruling R13). Only running out of rows shrinks the stock.
    total = min(total, sum(available.values()))
    if total <= 0:
        raise ValueError("no prompt left in any domain")
    targets = _fill(total, domain_weights, available)
    chosen: list[_Prompt] = []
    for domain, target in targets.items():
        members = [s for s in sources if s.domain == domain]
        take = _fill(min(target, available[domain]), {s.name: s.weight for s in members},
                     {s.name: len(kept[s.name]) for s in members})
        for source in members:
            rows = kept[source.name]
            picked = sorted(rng.sample(range(len(rows)), take[source.name]))
            chosen.extend(rows[i] for i in picked)
    return chosen


BOXED_DOMAINS = frozenset({"math", "science"})


def answer_instruction(prompt: _Prompt) -> str:
    """What a verifiable math or science prompt gets appended: the math environment's own
    final-answer instruction. A multiple-choice prompt keeps its own format (the repo has no
    letter instruction); dedup and decontamination ran on the prompt without it."""
    if (prompt.reference is None or prompt.source.domain not in BOXED_DOMAINS
            or prompt.reference.get("kind") == "mcq"):
        return ""
    from reliquary.environment.openmathinstruct import _ANSWER_FORMAT_INSTRUCTION

    return _ANSWER_FORMAT_INSTRUCTION


def _shard(directory: Path, set_id: str, prompts: list[_Prompt], *, n: int, seed: int,
           overlap: _EvalOverlap, created_at: float) -> ShardCard:
    from reliquary.eval.prompt_source import eval_source_for
    from reliquary.eval.protocol import digest
    from reliquary.eval.sets import INTERACTION, SET_SCHEMA, prompt_sha256, write_set

    rows, grading = [], []
    domains: dict[str, int] = {}
    sources: dict[str, int] = {}
    for ordinal, prompt in enumerate(prompts):
        problem_id = f"{set_id}-{ordinal:06d}"
        source = prompt.source
        text = prompt.text + answer_instruction(prompt)
        rows.append({"problem_id": problem_id, "env": source.name, "set_id": set_id,
                     "interaction": INTERACTION,
                     "messages": [{"role": "user", "content": text}]})
        grading.append({"problem_id": problem_id, "source": source.name,
                        "hf_repo": source.hf_repo, "config": source.config,
                        "split": source.split, "source_index": prompt.index,
                        "domain": source.domain, "licence": source.licence,
                        "prompt_sha256": prompt_sha256(text),
                        "reference_sha256": (None if prompt.reference is None
                                             else digest(prompt.reference)),
                        "reference": prompt.reference})
        domains[source.domain] = domains.get(source.domain, 0) + 1
        sources[source.name] = sources.get(source.name, 0) + 1
    licences = {p.source.name: p.source.licence for p in prompts}
    card = {
        "schema": SET_SCHEMA, "set_id": set_id, "env": "base", "source": "base-stock",
        "source_kind": BASE_STOCK_SOURCE_KIND, "interaction": INTERACTION, "split": None,
        "count": len(rows), "n": n, "seed": seed, "verifiable": n == VERIFIABLE_N,
        "domains": domains, "sources": sources, "licences": dict(sorted(licences.items())),
        "order": "a seeded shuffle of the stock; an order of N problems takes the first N",
        "created_at": created_at, "prompt_template_id": None, "default_max_new_tokens": None,
        "environment_manifest_sha256": None,
        "disjointness": {"eval_ngram": EVAL_NGRAM, "eval_sets": overlap.files,
                         "note": "prompts sharing a 13-gram with these eval sets were dropped"},
    }
    write_set(directory / set_id, rows, grading, card)
    body = (directory / set_id / "prompts.jsonl").read_bytes()
    return ShardCard(set_id=set_id, prompt_source=eval_source_for(set_id, body, len(rows)).name,
                     count=len(rows), n=n, domains=domains)


def build_stock(out: Path, *, total: int, seed: int, eval_sets: Path,
                shard_size: int = MAX_SHARD_SIZE,
                sources: Sequence[StockSource] = SOURCES,
                open_rows: Callable[[StockSource], Iterable[Mapping]] = stream_hf_rows,
                domain_weights: Mapping[str, float] = DOMAIN_WEIGHTS,
                clock: Callable[[], float] = time.time) -> list[ShardCard]:
    """Build the stock into ``out`` (absent or empty) and write its ``manifest.json``."""
    if total <= 0:
        raise ValueError("total must be positive")
    if not 1 <= shard_size <= MAX_SHARD_SIZE:
        raise ValueError(f"shard size must be in [1, {MAX_SHARD_SIZE}]")
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty: a stock is built once")
    sources = tuple(sources)
    check_sources(sources)
    _check_weights(sources, domain_weights)
    overlap = _EvalOverlap(Path(eval_sets))
    dropped = dict.fromkeys(("row_licence", "unusable", "pii", "eval_overlap", "exact_duplicate",
                             "near_duplicate"), 0)
    kept = _collect(sources, open_rows, overlap, dropped)
    rng = random.Random(seed)
    chosen = _sample(sources, kept, total, domain_weights, rng)
    rng.shuffle(chosen)
    created_at = clock()
    cards: list[ShardCard] = []
    for label, n in (("verifiable", VERIFIABLE_N), ("open", OPEN_N)):
        group = [p for p in chosen if (p.reference is not None) == (n == VERIFIABLE_N)]
        for number, start in enumerate(range(0, len(group), shard_size)):
            cards.append(_shard(out, f"base-s{seed}-{label}-{number:04d}",
                                group[start:start + shard_size], n=n, seed=seed,
                                overlap=overlap, created_at=created_at))
    domains: dict[str, int] = {}
    per_source = dict.fromkeys((s.name for s in sources), 0)
    for prompt in chosen:
        domains[prompt.source.domain] = domains.get(prompt.source.domain, 0) + 1
        per_source[prompt.source.name] += 1
    manifest = {
        "schema": MANIFEST_SCHEMA, "seed": seed, "requested_total": total,
        "total": len(chosen), "shard_size": shard_size, "created_at": created_at,
        "domain_weights": {d: {"requested": w, "actual": round(domains.get(d, 0) / len(chosen), 6)}
                           for d, w in domain_weights.items()},
        "sources": {s.name: {"hf_repo": s.hf_repo, "config": s.config, "split": s.split,
                             "domain": s.domain, "licence": s.licence,
                             "verifiable": s.verifiable, "weight": s.weight} for s in sources},
        "eval_sets": overlap.files,
        "eval_sets_without_ngrams": overlap.without_ngrams,
        "dropped": dropped,
        "kept": {name: len(rows) for name, rows in kept.items()},
        "counts": {"domains": {d: domains[d] for d in domain_weights if d in domains},
                   "sources": per_source},
        "shards": cards,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return cards


def read_manifest(out: Path) -> dict:
    return json.loads((Path(out) / "manifest.json").read_text())


__all__ = ["ShardCard", "answer_instruction", "build_stock", "exact_key", "has_pii", "normalise", "read_manifest"]
