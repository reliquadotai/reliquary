"""An eval set as a corpus job's prompt source.

A job generating an evaluation names its prompts ``eval-set:<set_id>:<n>:<sha256>``:
the first ``n`` problems of the frozen set, whose ``prompts.jsonl`` lines hash to
``sha256``. The prompt text is the set's rendered user turn, wrapped by the
model's chat template like any chat-template job. No grading data is involved:
the set's ``grading.jsonl`` never leaves the admin host.

Row ``i`` of the job is line ``i`` of the set, so ``prompt_index`` maps to the
set's ``problem_id`` through the set's recorded order.

The lines come from wherever this process can read them, checked against the
sha256 the source names: a directory (``RELIQUARY_EVAL_SETS_DIR``), the subnet
bucket (validators, the admin host), or bytes handed over by the control that
serves the job (miners, ``GET /corpus/jobs/{job_id}/eval-prompts``).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import logging
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from reliquary.corpus.encoding import token_ids_text

EVAL_SOURCE_PREFIX = "eval-set:"
# Job ids of evaluation jobs are `<admin task prefix>eval-`: the eval control
# serves them, the corpus control never.
TASK_PREFIX_ENV = "RELIQUARY_ADMIN_TASK_PREFIX"
DEFAULT_TASK_PREFIX = "order-"


def eval_job_prefix(task_prefix: str | None = None) -> str:
    """``${RELIQUARY_ADMIN_TASK_PREFIX}eval-`` (``order-eval-`` by default)."""
    base = task_prefix if task_prefix is not None else (
        os.environ.get(TASK_PREFIX_ENV, "").strip() or DEFAULT_TASK_PREFIX)
    return f"{base}eval-"


def is_eval_job_id(job_id, task_prefix: str | None = None) -> bool:
    return str(job_id or "").startswith(eval_job_prefix(task_prefix))


def gen_job_prefix(task_prefix: str | None = None) -> str:
    """``${RELIQUARY_ADMIN_TASK_PREFIX}gen-`` (``order-gen-`` by default): a
    generation order on any model, served by the order control."""
    return f"{eval_job_prefix(task_prefix)[:-len('eval-')]}gen-"


def is_gen_job_id(job_id, task_prefix: str | None = None) -> bool:
    return str(job_id or "").startswith(gen_job_prefix(task_prefix))


def tinker_job_prefix(task_prefix: str | None = None) -> str:
    """``${RELIQUARY_ADMIN_TASK_PREFIX}tinker-`` (``order-tinker-`` by default): a Tinker market's job, served by
    its market (``reliquary.tinker_market``), never by the corpus or the order control."""
    return f"{eval_job_prefix(task_prefix)[:-len('eval-')]}tinker-"


def is_tinker_job_id(job_id, task_prefix: str | None = None) -> bool:
    return str(job_id or "").startswith(tinker_job_prefix(task_prefix))


def is_order_job_id(job_id, task_prefix: str | None = None) -> bool:
    """An order job (eval or generation): the order control's, never the corpus control's."""
    return is_eval_job_id(job_id, task_prefix) or is_gen_job_id(job_id, task_prefix)


def order_jobs_route_regex(task_prefix: str | None = None) -> str:
    """The nginx location regex of every order job's routes, from the one
    prefix setting (``RELIQUARY_ADMIN_TASK_PREFIX``)."""
    base = eval_job_prefix(task_prefix)[:-len("eval-")]
    escaped = "".join(f"\\{c}" if c in ".^$*+?{}[]\\|()" else c for c in base)
    return f"^/corpus/jobs/{escaped}(eval|gen)-"


def order_routes_nginx(task_prefix: str | None = None, *, port: int = 8791,
                       owner_leases: bool = False) -> str:
    """The nginx locations sending order jobs and their executors to the order
    control (``reliquary corpus order-nginx`` prints them)."""
    locations = (
        "# Order jobs (eval and generation): miners' scoped reads, submits and sandbox\n"
        "# sessions (a close carries up to 9 MiB: keep client_max_body_size >= 9m).\n"
        f"location ~ {order_jobs_route_regex(task_prefix)} {{\n"
        f"    proxy_pass http://127.0.0.1:{port};\n}}\n"
        "# Their executors (audit pairs and qualification): never the corpus control's.\n"
        "location ~ ^/corpus/internal/eval-audit/ {\n"
        f"    proxy_pass http://127.0.0.1:{port};\n}}\n")
    if owner_leases:
        # Only on the TLS vhost whose owner journal lives on this order control.
        locations += (
            "location = /corpus/owner/lease-observations {\n"
            "    limit_except GET { deny all; }\n"
            "    proxy_cache off;\n"
            "    proxy_set_header Authorization $http_authorization;\n"
            "    proxy_set_header X-Owner-Lease-Metrics $http_x_owner_lease_metrics;\n"
            f"    proxy_pass http://127.0.0.1:{port};\n}}\n")
    return locations
SETS_DIR_ENV = "RELIQUARY_EVAL_SETS_DIR"
_SOURCE_RE = re.compile(
    r"\Aeval-set:([a-z0-9][a-z0-9_-]{0,127}):([1-9][0-9]{0,8}):([0-9a-f]{64})\Z")

logger = logging.getLogger(__name__)
_lock = threading.Lock()
# (set_id, n, sha256) -> (the rows, their bytes), once checked.
_loaded: dict[tuple[str, int, str], tuple[tuple[dict, ...], bytes]] = {}


@dataclass(frozen=True)
class EvalSource:
    set_id: str
    count: int
    sha256: str

    @property
    def name(self) -> str:
        return f"{EVAL_SOURCE_PREFIX}{self.set_id}:{self.count}:{self.sha256}"


def is_eval_source(prompt_source: str) -> bool:
    return isinstance(prompt_source, str) and prompt_source.startswith(EVAL_SOURCE_PREFIX)


def parse_eval_source(prompt_source: str) -> EvalSource:
    match = _SOURCE_RE.match(prompt_source or "")
    if match is None:
        raise ValueError(f"{prompt_source!r} is not an eval-set prompt source")
    return EvalSource(match.group(1), int(match.group(2)), match.group(3))


def head_lines(body: bytes, count: int) -> bytes:
    """The first ``count`` lines of a JSONL body, each with its newline."""
    lines = body.splitlines(keepends=True)
    if len(lines) < count:
        raise ValueError(f"the set holds {len(lines)} problems, fewer than {count}")
    return b"".join(lines[:count])


def eval_source_for(set_id: str, prompts_body: bytes, count: int) -> EvalSource:
    """The source naming the first ``count`` problems of a set's prompts."""
    head = head_lines(prompts_body, count)
    return EvalSource(set_id, count, hashlib.sha256(head).hexdigest())


def declared_environment(contract, prompt_source: str) -> str | None:
    """The environment a job's task contract declares for its prompts.

    A catalog job's is its prompt source. An eval job's prompt source names a
    frozen set, and its contract declares the set's own environment (its
    catalog source, or the external eval environment): the one environment
    the contract holds. None when there is no single one to name."""
    if not is_eval_source(prompt_source):
        return prompt_source
    names = list(((contract or {}).get("environments") or {}))
    return names[0] if len(names) == 1 else None


def single_turn_messages(messages) -> tuple[str | None, str] | None:
    """``(system, user)`` of a row's messages, or None: one user turn, optionally
    after one system turn, both non-empty text. Anything else would be dropped
    or reordered silently by whoever renders it."""
    if not isinstance(messages, list) or not 1 <= len(messages) <= 2:
        return None
    if not all(isinstance(m, dict) and isinstance(m.get("content"), str) and m["content"]
               for m in messages):
        return None
    roles = [m.get("role") for m in messages]
    if roles == ["user"]:
        return None, messages[0]["content"]
    if roles == ["system", "user"]:
        return messages[0]["content"], messages[1]["content"]
    return None


REFERENCE_INTERACTIONS = frozenset({"episode", "swe", "signed_bridged"})
"""Sets whose rows name a source row instead of carrying rendered messages: the job
rebuilds the task from ``(split, source_index)`` and checks it is ``instance_id``."""


def reference_of(row: Mapping) -> tuple[str, int, str] | None:
    """``(split, source_index, instance_id)`` of a reference row, None when the row
    is not a well-formed one: a reference interaction, a non-empty split and instance
    id, a non-negative integer index (a bool is not one)."""
    if not isinstance(row, Mapping) or row.get("interaction") not in REFERENCE_INTERACTIONS:
        return None
    split, index, instance_id = row.get("split"), row.get("source_index"), row.get("instance_id")
    if (not isinstance(split, str) or not split or type(index) is not int or index < 0
            or not isinstance(instance_id, str) or not instance_id):
        return None
    return split, index, instance_id


def set_interaction(rows: Sequence[Mapping]) -> str:
    """``"single_turn"`` (rows without an ``interaction``, or saying so), ``"episode"``
    ``"swe"`` or ``"signed_bridged"`` (a bridged env on the signed sandbox): the one interaction of the set. A mix, an unknown interaction or no
    row at all is refused: a set is rendered, replayed and graded one way."""
    if not rows:
        raise ValueError("a set holds no row")
    kinds = {(row.get("interaction") or "single_turn") for row in rows}
    unknown = kinds - REFERENCE_INTERACTIONS - {"single_turn"}
    if unknown:
        raise ValueError(f"unknown interaction {sorted(unknown)[0]!r}")
    if len(kinds) > 1:
        raise ValueError(f"a set cannot mix interactions ({', '.join(sorted(kinds))})")
    return next(iter(kinds))


def register_eval_prompts(source: EvalSource, body: bytes) -> tuple[dict, ...]:
    """Check ``body`` (the job's lines, or the whole set's) against the source
    and keep the rows."""
    head = head_lines(body, source.count)
    if hashlib.sha256(head).hexdigest() != source.sha256:
        raise ValueError(f"the prompts of {source.set_id!r} do not hash to the job's sha256")
    rows = tuple(json.loads(line) for line in head.splitlines())
    if set_interaction(rows) == "single_turn":
        for row in rows:
            if "prompt_token_ids" in row:
                # A prompt given as token ids, already rendered (a batch request's): exactly that, no messages.
                if "messages" in row:
                    raise ValueError(f"problem {row.get('problem_id')!r} carries both messages and token ids")
                token_ids_text(row["prompt_token_ids"])
            elif single_turn_messages(row.get("messages")) is None:
                raise ValueError(f"problem {row.get('problem_id')!r} is not one user turn, "
                                 "optionally after one system turn")
    else:
        for row in rows:
            if reference_of(row) is None:
                raise ValueError(f"problem {row.get('problem_id')!r} is not a well-formed "
                                 "row reference (split, source_index, instance_id)")
        if len({row["split"] for row in rows}) > 1:
            raise ValueError("a set of row references holds rows of one split")
    with _lock:
        _loaded[(source.set_id, source.count, source.sha256)] = (rows, head)
    return rows


def forget_eval_prompts(source: EvalSource) -> None:
    """A job unwired: its rows are not kept."""
    with _lock:
        _loaded.pop((source.set_id, source.count, source.sha256), None)


def job_prompt_lines(source: EvalSource) -> bytes:
    """The job's own lines, byte for byte, as a miner fetches them."""
    load_eval_rows(source)
    with _lock:
        return _loaded[(source.set_id, source.count, source.sha256)][1]


def _from_directory(source: EvalSource) -> bytes | None:
    root = os.environ.get(SETS_DIR_ENV, "").strip()
    if not root:
        return None
    path = Path(root) / source.set_id / "prompts.jsonl"
    return path.read_bytes() if path.exists() else None


def _from_subnet_bucket(source: EvalSource) -> bytes | None:
    import asyncio
    from concurrent.futures import ThreadPoolExecutor

    from reliquary.eval.storage import SubnetEvalStore, subnet_key

    key = subnet_key(source.set_id, "prompts.jsonl")

    async def read():
        return await SubnetEvalStore().get_bytes(key)

    # Called from sync code that may itself run inside an event loop.
    with ThreadPoolExecutor(max_workers=1) as pool:
        body = pool.submit(asyncio.run, read()).result()
    if body is None:
        logger.warning("eval set prompts not in the subnet bucket: %s", key)
    return body


# Tried in order; tests replace this list.
FETCHERS: list[Callable[[EvalSource], bytes | None]] = [_from_directory, _from_subnet_bucket]


def load_eval_rows(source: EvalSource) -> tuple[dict, ...]:
    with _lock:
        loaded = _loaded.get((source.set_id, source.count, source.sha256))
    if loaded is not None:
        return loaded[0]
    for fetch in FETCHERS:
        body = fetch(source)
        if body is not None:
            return register_eval_prompts(source, body)
    raise ValueError(f"the prompts of eval set {source.set_id!r} are not readable here")


class EvalSetEnvironment:
    """The job's rows, in the single-turn shape a corpus prompt job reads."""

    def __init__(self, source: EvalSource, rows: tuple[dict, ...]) -> None:
        self.name = source.name
        self._rows = rows

    def __len__(self) -> int:
        return len(self._rows)

    def get_problem(self, index: int) -> dict:
        row = self._rows[int(index)]
        if "prompt_token_ids" in row:
            # Rendered already: the chat template renderer hands it back as it is (``encoding``).
            return {"prompt": token_ids_text(row["prompt_token_ids"]), "id": row["problem_id"],
                    "problem_id": row["problem_id"]}
        system, prompt = single_turn_messages(row["messages"])
        problem = {"prompt": prompt, "id": row["problem_id"], "problem_id": row["problem_id"]}
        if system is not None:
            problem["system"] = system
        return problem

    def problem_id(self, index: int) -> str:
        return self._rows[int(index)]["problem_id"]


class EvalSetSpec:
    """What ``resolve_prompt_source`` hands back for an eval-set source."""

    interaction_mode = "single_turn"

    def __init__(self, prompt_source: str) -> None:
        self.source = parse_eval_source(prompt_source)
        self.name = prompt_source

    def create(self) -> EvalSetEnvironment:
        return EvalSetEnvironment(self.source, load_eval_rows(self.source))


__all__ = [
    "eval_job_prefix",
    "gen_job_prefix",
    "is_eval_job_id",
    "is_gen_job_id",
    "is_order_job_id",
    "order_jobs_route_regex",
    "order_routes_nginx",
    "EVAL_SOURCE_PREFIX",
    "EvalSetEnvironment",
    "EvalSetSpec",
    "EvalSource",
    "FETCHERS",
    "eval_source_for",
    "forget_eval_prompts",
    "head_lines",
    "is_eval_source",
    "job_prompt_lines",
    "load_eval_rows",
    "parse_eval_source",
    "register_eval_prompts",
    "REFERENCE_INTERACTIONS",
    "reference_of",
    "set_interaction",
    "single_turn_messages",
    "declared_environment",
]
