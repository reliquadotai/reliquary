"""The HTTP face of a corpus generation job.

This module is where the validator's own view of a submission is built.
``admit()`` decides, but it decides on numbers, and those numbers are this
module's obligation: ``token_counts``, ``last_token_ids`` and ``digests`` are
all derived here from the submitted token arrays. Nothing the miner *declares*
about its completions is forwarded — forward a digest and the duplicate check
becomes decoration. The wire carries no termination label either: the miner's
word about how its own completion ended is a claim, ``check_termination``
derives the truth from the tokens, and a field nothing reads could only refuse
a miner that spells its label differently.

Its own module rather than a handler inside ``server.py``: the corpus path
shares no state with the RL window machinery, and mounting is a separate,
reversible step.
"""

from __future__ import annotations

import asyncio
import base64
import collections
import contextlib
import functools
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
import logging
import math
import os
import re
import threading
import time
from typing import Any, NamedTuple, Protocol

from fastapi import APIRouter, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute

from reliquary.corpus.admission import (
    Verdict,
    admit,
    admit_twin,
    out_of_range_detail,
    skip,
    skip_refusal,
    skip_target,
)
from reliquary.corpus.checks import CheckResult, completion_digest
from reliquary.corpus.eval_draw import attempt_digests, has_draw, slot_count, slot_key
from reliquary.corpus.job import PROMPT_ORDER_MINER_WALK, JobError, JobSpec, job_dtype
from reliquary.corpus.slots import OPEN_ENCODING, SlotLedger
from reliquary.corpus.walk import CursorLedger, job_walk_index
from reliquary.environment.agentic.types import EpisodeTask
from reliquary.environment.registry import ENVIRONMENT_SPECS
from reliquary.infrastructure.corpus_job_store import (
    CorpusSegmentCorrupt,
    CorpusStoreConflict,
)
from reliquary.protocol.corpus_submission import (
    MAX_RENDERED_PROMPT_CHARS,
    CorpusAskRequest,
    CorpusAskResponse,
    CorpusExitRequest,
    CorpusLeaseReleaseRequest,
    CorpusLeaseRequest,
    CorpusLeaseResponse,
    CorpusRejectReason,
    CorpusSkipRequest,
    CorpusSkipResponse,
    CorpusStandingAskRequest,
    CorpusSubmissionRequest,
    CorpusSubmissionResponse,
)
from reliquary.infrastructure.corpus_record_store import RECORD_SCHEMA_V2
from reliquary.validator.agentic_intake import IntakeFacts, ReplayUnavailable
from reliquary.validator.corpus_text import (
    Renderer,
    check_prompt_fidelity,
    check_text_matches_tokens,
)

logger = logging.getLogger(__name__)

SUBMIT_PATH = "/corpus/submit"
JOB_PATH = "/corpus/job"
CURSOR_PATH = "/corpus/cursor/{hotkey}"
# Job-scoped reads, for a validator serving several jobs on one model.
JOBS_PATH = "/corpus/jobs"
# A served job's state in `JOBS_PATH`'s ``orders``.
ORDER_OPEN, ORDER_STARTING, ORDER_PAUSED, ORDER_DRAINING = "open", "starting", "paused", "draining"
# A job the registry lists that this process is still wiring (`CorpusJobRoutes.restoring`): a miner keeps what it
# mines on it and starts nothing new there.
ORDER_RESTORING = "restoring"
JOB_SCOPED_PATH = "/corpus/jobs/{job_id}/job"
CURSOR_SCOPED_PATH = "/corpus/jobs/{job_id}/cursor/{hotkey}"
# Check before generating: where a hotkey's walk stands and whether that prompt
# still has a slot, and the signed step over it when it has none.
NEXT_PATH = "/corpus/next/{hotkey}"
NEXT_SCOPED_PATH = "/corpus/jobs/{job_id}/next/{hotkey}"
SKIP_PATH = "/corpus/skip"
SKIP_SCOPED_PATH = "/corpus/jobs/{job_id}/skip"
# Check before starting an episode: which of the job's prompts still have a
# slot, whatever its prompt order (a free job has no walk for `next` to read).
OPEN_PATH = "/corpus/open"
# A draw job's light leases (``corpus.draw_leases``).
LEASE_PATH = "/corpus/lease"
LEASE_RELEASE_PATH = "/corpus/lease/release"
LEASE_SCOPED_PATH = "/corpus/jobs/{job_id}/lease"
LEASE_RELEASE_SCOPED_PATH = "/corpus/jobs/{job_id}/lease/release"
# A lease request is fresh within this many seconds of its ``issued_at``; its nonce is single-use meanwhile.
LEASE_REQUEST_SKEW_SECONDS = 120.0
# An accepted submission of a hotkey whose offer swaps carries up to this many next leases (its slots permitting).
SWAP_LEASES = 4
# A job priced by auction (``corpus.token_auction``): a hotkey's ask, and the job's public rounds.
ASK_PATH = "/corpus/ask"
ASK_SCOPED_PATH = "/corpus/jobs/{job_id}/ask"
AUCTION_SCOPED_PATH = "/corpus/jobs/{job_id}/auction"
# A job priced by contract (``corpus.order_contracts``): a hotkey's standing offer per market, and its exit.
STANDING_ASKS_PATH = "/corpus/asks"
EXIT_SCOPED_PATH = "/corpus/jobs/{job_id}/exit"
# What an accepted record of a job priced by auction carries: its lease's price per token (pool share) and the
# debt taken back from it. A retried submission keeps the ones its first acceptance recorded.
LEASE_RECORD_KEYS = ("lease_price", "lease_debit")
# A job priced by contract adds its lease's audit share (optional: a record without it audits at the job's q).
LEASE_Q_KEY = "lease_q"
# A contract order's tail twin (``draw_leases.grant_twin``): paid at its lease's price, never delivered nor billed.
TAIL_TWIN_KEY = "tail_twin"
# A prompt longer than this (in characters) is tokenized off the event loop.
PROMPT_COUNT_INLINE_CHARS = 32_768


def _priced_by_contract(auction) -> bool:
    from reliquary.corpus.order_contracts import OrderContracts

    return isinstance(auction, OrderContracts)


def _is_base(auction) -> bool:
    from reliquary.corpus.base_order import BaseOrder

    return isinstance(auction, BaseOrder)


def _blocks(auction) -> bool:
    """Whether ``auction``'s calls may block: a contract or base order reads coldkeys and the shared standing
    under a file lock."""
    return _priced_by_contract(auction) or _is_base(auction)


async def _off_loop(auction, fn, *args, **kwargs):
    """``fn(*args, **kwargs)``, off the event loop when ``auction``'s calls may block (``_blocks``). An auction's
    run inline, as before."""
    if _blocks(auction):
        return await asyncio.to_thread(functools.partial(fn, *args, **kwargs))
    return fn(*args, **kwargs)


# Base orders ending off the event loop: held until done.
_ENDING: set[asyncio.Task] = set()


def _end_base(order) -> None:
    """A base order stops leasing (``BaseOrder.end``, which writes its state): off the event loop when called on it."""
    def end() -> None:
        try:
            order.end()
        except Exception:
            logger.exception("base order of a retired job not ended")

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        end()                           # a worker thread (a finished job's close) or no loop
        return
    task = loop.create_task(_off_loop(order, end))
    _ENDING.add(task)
    task.add_done_callback(_ENDING.discard)


def end_contracts(router) -> None:
    """A job priced by contract is over (retired, cancelled, finished): its contracts end and give their
    reservations back (``OrderContracts.end``). A base order stops leasing (``BaseOrder.end``). Nothing for any
    other job."""
    auction = getattr(router, "auction", None)
    if _is_base(auction):
        _end_base(auction)
        return
    if not _priced_by_contract(auction):
        return
    from reliquary.corpus.order_contracts import ENDED

    if auction.phase == ENDED:
        return
    try:
        auction.end()
    except Exception:
        logger.exception("contracts of a retired job not ended; their reservations expire on their own")


def _same_record(standing: Mapping, record: Mapping, arrival) -> bool:
    """``standing`` is ``record`` accepted at ``arrival``, with the lease terms its first acceptance recorded."""
    expected = {**record, "received_at": arrival}
    for key in (*LEASE_RECORD_KEYS, LEASE_Q_KEY, TAIL_TWIN_KEY):
        expected.pop(key, None)
        if key in standing:
            expected[key] = standing[key]
    if "prompt_token_count" not in standing:
        # Accepted by a binary that did not count prompts.
        expected.pop("prompt_token_count", None)
    return dict(standing) == expected


async def count_prompt_tokens(tokenizer, rendered_prompt: str) -> int | None:
    """The prompt's length in the job's tokens, as the auditor tokenizes it; None
    when it cannot be counted (the record then carries none, and its prompt is
    never paid for)."""
    from reliquary.corpus.encoding import prompt_token_ids

    try:
        if len(rendered_prompt) > PROMPT_COUNT_INLINE_CHARS:
            return len(await asyncio.to_thread(prompt_token_ids, tokenizer, rendered_prompt))
        return len(prompt_token_ids(tokenizer, rendered_prompt))
    except Exception:
        logger.warning("corpus prompt could not be counted; its record carries no prompt count",
                       exc_info=True)
        return None
OPEN_SCOPED_PATH = "/corpus/jobs/{job_id}/open"
# How long one computed open map answers every caller, and what a client or a
# proxy in front may keep it: a miner acts on it for minutes anyway.
OPEN_CACHE_SECONDS = 5.0
# One bit per prompt: 128 KiB of bitmap at this count. A generated source
# declares up to 1 << 31 prompts; past this the route refuses rather than
# build (and ship) a map that size.
OPEN_MAX_PROMPTS = 1 << 20


def _open_clock() -> float:
    return time.monotonic()

# The record's own schema tag, so a reader of the bucket can tell what shape
# to expect before it parses the rest of the document.
RECORD_SCHEMA = "reliquary/corpus-submission-record/v1"

# Rulings P9/P10: a corpus submission body is refused past a cap, before it is
# parsed; the cap is the job's `worst_case_body`, never below this. A 60k-token
# trajectory is < 1 MB of ids, ~0.7 MB of proofs, a 1 MiB rendered prompt and a
# diff: about 3x headroom for an episode job.
MIN_SUBMIT_BODY_BYTES = 8 * 1024 * 1024
# Mirrors `DEFAULT_WRITE_ATTEMPTS` below: a handful of rounds against a
# transient bucket fault, not a queue a miner's request should block behind.
RECORD_WRITE_ATTEMPTS = 3

# Validators at different versions share one ledger object, and this repo ships
# `:latest` behind Watchtower, so an older reader that IGNORED a field it did
# not know would DELETE it on its next read-modify-write — silent loss on the
# money object. So each schema is read under its own field set and anything
# else is refused. v2 moved the seen set into sealed segments under NEW field
# names, never `seen`: a pre-v2 binary refuses a v2 object by its field check
# (a 500, before any write), so rolling back to a pre-v2 image without
# `corpus ledgers downgrade` is a corpus outage, not corruption. For v3 and
# later the schema marker gives the named failure instead.
LEDGER_SCHEMA_V1 = "reliquary/corpus-ledgers/v1"
LEDGER_SCHEMA_V2 = "reliquary/corpus-ledgers/v2"
LEDGER_SCHEMA_V3 = "reliquary/corpus-ledgers/v3"
# The schema this binary writes.
LEDGER_SCHEMA = LEDGER_SCHEMA_V2
LEDGER_FIELDS = {
    LEDGER_SCHEMA_V1: frozenset({"schema", "slots", "cursors", "seen"}),
    LEDGER_SCHEMA_V2: frozenset(
        # `failed` only on an eval job's ledger, written only once a
        # submission failed: every other ledger is byte-identical.
        {"schema", "slots", "cursors", "seen_pending", "seen_segments", "failed"}
    ),
    LEDGER_SCHEMA_V3: frozenset({"schema", "slots", "cursors", "seen_pending",
                                "seen_segments", "failed", "pending_records"}),
}

# Pending digests are sealed into a segment once this many accumulate, so the
# ledger rewritten on every submission stays small.
SEAL_THRESHOLD = 1024
# The most digests one segment holds (~270 KB), and how many segment GETs or
# PUTs run at once when many move together (startup, migration).
SEGMENT_MAX = 4096
SEGMENT_PARALLELISM = 8

# Contention is a two-writer race, not a queue, so a handful of rounds is
# plenty; past that the miner is better served by a retryable failure than by
# a request that never returns.
DEFAULT_WRITE_ATTEMPTS = 4

# How long a submission waits for a turn not yet taken. Storage retries can
# hold a taken turn longer; this timeout never abandons its durable writes.
LEDGER_LOCK_TIMEOUT_SECONDS = 30.0

# The most submissions and skips one ledger turn decides (group commit): one
# read and one compare-and-swap for all of them instead of one each.
LEDGER_BATCH_MAX = 64

# Each resolved source holds a built environment, and a validator serves only a
# handful of live jobs at once, so the cache is bounded rather than growing with
# every job this process has ever seen.
MAX_RESOLVED_PROMPT_SOURCES = 8

try:
    from botocore.exceptions import BotoCoreError, ClientError
except ImportError:  # pragma: no cover - botocore ships with the store
    BotoCoreError = ClientError = OSError

# A bucket that cannot be reached right now (throttled, 5xx, reset, timeout).
# Answered 503 so a miner retries instead of halting on a permanent 500; the
# corrupt manifest/ledger cases keep their named 500s.
_STORE_TRANSPORT_ERRORS = (ClientError, BotoCoreError, OSError, asyncio.TimeoutError)


class LedgerSnapshotError(Exception):
    """The stored ledgers do not describe this job.

    The job store moves snapshots as raw dicts and has no job in scope to
    check them against, so this is the first layer that can tell a corrupt
    ledger object from a valid one.
    """


class CorpusSignatureUnavailable(Exception):
    """This validator cannot check any corpus signature, whatever it carries.

    Raised by a verifier instead of returning False, because the two are
    different facts: False says the miner's signature did not check out, and
    this says nothing about the miner at all.
    """


class CorpusPromptSourceError(ValueError):
    """The job's ``prompt_source`` cannot be resolved to the rows it claims.

    A ``ValueError`` so that `jobs create`, which already refuses a manifest on
    ``ValueError``, rejects such a source at declaration.
    """


class CorpusJobStore(Protocol):
    """The store calls the endpoint makes, bound to their bucket."""

    async def read_job(self, job_id: str) -> tuple[JobSpec | None, str | None]: ...

    async def read_ledgers(self, job_id: str) -> tuple[dict, str | None]: ...

    async def write_ledgers(
        self, job_id: str, snapshot: Mapping[str, Any], etag: str | None
    ) -> str | None: ...

    async def write_seen_segment(self, job_id: str, digests: Sequence[str]) -> str: ...

    async def read_seen_segment(self, job_id: str, segment_id: str) -> tuple[str, ...]: ...


class Tokenizer(Protocol):
    def decode(self, ids: Sequence[int], **kwargs: Any) -> str: ...


# --------------------------------------------------------------------------
# The prompt source
# --------------------------------------------------------------------------


class EnvironmentPromptJob:
    """A ``JobSpec`` plus the environment its ``prompt_source`` names, in the
    shape ``check_prompt_fidelity`` takes.

    ``JobSpec`` carries the manifest and no prompt text, so it cannot satisfy
    ``PromptJob`` by itself; the environment holds the rows and the manifest
    says how many of them this job owns.
    """

    __slots__ = ("_job", "_environment")

    def __init__(self, job: JobSpec, environment: Any) -> None:
        self._job = job
        self._environment = environment

    def task_for(self, prompt_index: int) -> EpisodeTask:
        return self._environment.get_task(_owned_position(self._job, prompt_index))


class SingleTurnPromptJob:
    """The same shape over a single-turn environment, whose rows answer
    ``get_problem`` and come back already rendered.

    Both jobs satisfy one ``PromptJob``, so ``check_prompt_fidelity`` never
    learns which mode it is serving: the difference between an episode prompt
    and a single-turn one is entirely here and in the renderer beside it.
    """

    __slots__ = ("_job", "_environment")

    def __init__(self, job: JobSpec, environment: Any) -> None:
        self._job = job
        self._environment = environment

    def task_for(self, prompt_index: int) -> EpisodeTask:
        # `get_problem` WRAPS its index with modulo, so an out-of-range index
        # returns a valid prompt for a row this job does not own rather than
        # raising. Bounding before the call is what makes that impossible.
        position = _owned_position(self._job, prompt_index)
        problem = self._environment.get_problem(position)
        prompt = problem.get("prompt") if isinstance(problem, Mapping) else None
        if not isinstance(prompt, str) or not prompt:
            raise CorpusPromptSourceError(
                f"prompt source {self._job.prompt_source!r} returned no prompt "
                f"text for row {position}"
            )
        # A source that shares train between SFT and RL marks each row's use
        # (by problem identity, so a range typo cannot move it): a corpus job
        # sells SFT data and is never served an RL row.
        use = problem.get("use")
        if use is not None and use != "sft":
            raise CorpusPromptSourceError(
                f"row {position} of {self._job.prompt_source!r} is in its "
                f"{use!r} share, kept for RL; a corpus job is never served it"
            )
        _refuse_unless_one_user_turn(self._job, position, problem, prompt)
        # The row's identity here is its index: fidelity compares the prompt
        # text, and carrying the environment's own id would only add a way for
        # a source to hand back something `EpisodeTask` refuses.
        # An eval set's row may open with a system turn; only an eval set's,
        # so no catalog row can start rendering differently.
        from reliquary.eval.prompt_source import is_eval_source

        system = problem.get("system") if is_eval_source(self._job.prompt_source) else None
        return EpisodeTask(
            id=f"{self._job.prompt_source}#{position}", prompt=prompt, tools=(),
            metadata={"system": system} if isinstance(system, str) and system else {},
        )


def _refuse_unless_one_user_turn(
    job: JobSpec, position: int, problem: Mapping[str, Any], prompt: str
) -> None:
    """Refuse a row this path would serve as a different task.

    A single-turn job renders `prompt` as one user turn and nothing else. A
    source whose rows can carry more -- a frozen history, a task system
    message, tools (reliquary_general_v1's metadata says so per row) -- is
    served here only where the row is that one turn: each mark is checked on
    its own, so a row cannot get through on a `single_turn` it contradicts.
    A row that names the renderer it was drawn for (its thinking mode) is
    served only through that renderer. Sources whose rows carry none of these
    fields are unaffected.
    """
    reasons = []
    if problem.get("single_turn") is False:
        reasons.append("it is marked multi-turn")
    if problem.get("tools"):
        reasons.append("it carries tools")
    messages = problem.get("messages")
    if messages is not None and (
        not isinstance(messages, (list, tuple))
        or len(messages) != 1
        or not isinstance(messages[0], Mapping)
        or messages[0].get("role") != "user"
        or messages[0].get("content") != prompt
    ):
        reasons.append("its messages are not exactly that user turn")
    if reasons:
        raise CorpusPromptSourceError(
            f"row {position} of {job.prompt_source!r} is not one user turn "
            f"({'; '.join(reasons)}); a single-turn job renders its prompt alone "
            "and would serve it as a different task"
        )
    renderer = problem.get("renderer")
    if renderer is not None and renderer != job.renderer_id:
        raise CorpusPromptSourceError(
            f"row {position} of {job.prompt_source!r} was drawn for renderer "
            f"{renderer!r}; job {job.job_id!r} renders through {job.renderer_id!r}"
        )


# Renderer ids that wrap a single-turn row in the checkpoint's own chat
# template; the value is whether the template's thinking mode is on.
CHAT_TEMPLATE_RENDERERS = {
    "chat-template-v1": False,
    "chat-template-thinking-v1": True,
}


class ChatTemplatePromptRenderer:
    """The row as one user turn of the model's chat template, generation prompt
    appended. Miner and validator hold the same tokenizer (the job's revision),
    so both render the same text; ``tokenizer`` may be a zero-argument callable
    when the renderer is built before the tokenizer is loaded."""

    __slots__ = ("_tokenizer", "_thinking")

    def __init__(self, tokenizer: Any, *, thinking: bool) -> None:
        self._tokenizer = tokenizer
        self._thinking = thinking

    def initial_text(self, task: EpisodeTask) -> str:
        from reliquary.corpus.encoding import is_token_ids_text

        if is_token_ids_text(task.prompt):
            # A prompt given as token ids is rendered already: the ids are the whole prompt.
            return task.prompt
        tokenizer = self._tokenizer() if callable(self._tokenizer) and not hasattr(
            self._tokenizer, "apply_chat_template"
        ) else self._tokenizer
        system = (getattr(task, "metadata", None) or {}).get("system")
        messages = [{"role": "user", "content": task.prompt}]
        if system:
            messages.insert(0, {"role": "system", "content": system})
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self._thinking,
        )


class SingleTurnPromptRenderer:
    """The renderer half of the single-turn path: the prompt is already
    rendered when the environment hands it over, so this hands it back.

    It exists so both modes present the same two pieces — a task and a
    renderer — to one check, rather than the check growing a branch.
    """

    @staticmethod
    def initial_text(task: EpisodeTask) -> str:
        return task.prompt


class AgenticSourceSpec:
    """What `resolve_prompt_source` returns for the agentic contract
    environment: the job's `episode`, buildable (`create(job)`) into its
    SWE-smith rows. An eval job's rows (a signed job's: agentic eval jobs are
    refused) are its set's references, read through the bridged env
    (`agentic_swe.job_signed_source`)."""

    interaction_mode = "agentic"

    def __init__(self, episode: Any) -> None:
        self.episode = episode

    def create(self, job: JobSpec):
        from reliquary.environment import agentic_swe
        from reliquary.eval.rows import job_row_map

        try:
            if job_row_map(job).is_identity:
                return agentic_swe.load_swe_source(self.episode.env.num_images)
            return agentic_swe.job_signed_source(job)
        except ValueError as exc:
            raise CorpusPromptSourceError(str(exc)) from exc


class AgenticPromptJob:
    """The rows of an episode job, bounded to the ones it owns."""

    __slots__ = ("_job", "_source")

    def __init__(self, job: JobSpec, source: Any) -> None:
        self._job = job
        self._source = source

    @property
    def source(self):
        return self._source

    def task_for(self, prompt_index: int) -> EpisodeTask:
        return self._source.task_for(_owned_position(self._job, prompt_index))


class EpisodePromptRenderer:
    """An episode job's prompt is checked as token ids by its episode intake
    (`validator/agentic_intake.py`), never by the text fidelity check."""

    @staticmethod
    def initial_text(task: EpisodeTask) -> str:
        raise CorpusPromptSourceError(
            "an episode job's prompt is checked by its episode intake, not rendered as text")


class SuiteSourceSpec:
    """What `resolve_prompt_source` returns for a suite episode job: the
    registry environment it names, buildable (`create(job)`) into the job's
    tasks (`reliquary.corpus.suite_episode.job_suite_source`)."""

    interaction_mode = "agentic"

    def __init__(self, episode: Any) -> None:
        self.episode = episode

    def create(self, job: JobSpec):
        from reliquary.corpus.suite_episode import job_suite_source

        try:
            return job_suite_source(job)
        except ValueError as exc:
            raise CorpusPromptSourceError(str(exc)) from exc


def _resolve_suite(prompt_source: str, renderer_id: str | None, episode: Any) -> SuiteSourceSpec:
    from reliquary.corpus.suite_episode import suite_spec_refusal
    from reliquary.eval.prompt_source import is_eval_source

    if prompt_source != episode.env.name and not is_eval_source(prompt_source):
        raise CorpusPromptSourceError(
            f"a suite episode job draws its prompts from {episode.env.name!r} or an eval "
            f"set, not {prompt_source!r}")
    if renderer_id is not None and renderer_id != episode.renderer:
        raise CorpusPromptSourceError(
            f"the job's renderer_id {renderer_id!r} is not its episode.renderer {episode.renderer!r}")
    refusal = suite_spec_refusal(episode)
    if refusal:
        raise CorpusPromptSourceError(refusal)
    return SuiteSourceSpec(episode)


def _resolve_agentic(prompt_source: str, renderer_id: str | None, episode: Any) -> AgenticSourceSpec:
    from reliquary.environment import agentic_swe
    from reliquary.eval.prompt_source import is_eval_source
    from reliquary.protocol.agentic_source import AGENTIC_SWE_ENVIRONMENT

    if episode is not None and getattr(episode, "is_suite", False):
        return _resolve_suite(prompt_source, renderer_id, episode)
    if episode is None:
        raise CorpusPromptSourceError(
            f"prompt source {prompt_source!r} serves agentic episodes: a job reading it "
            "must declare `episode`")
    if prompt_source != AGENTIC_SWE_ENVIRONMENT and not is_eval_source(prompt_source):
        raise CorpusPromptSourceError(
            f"a job with `episode` draws its prompts from {AGENTIC_SWE_ENVIRONMENT!r} "
            f"or an eval set, not {prompt_source!r}")
    if renderer_id is not None and renderer_id != episode.renderer:
        raise CorpusPromptSourceError(
            f"the job's renderer_id {renderer_id!r} is not its episode.renderer {episode.renderer!r}")
    refusal = agentic_swe.episode_support_refusal(episode, need_verifiers=False)
    if refusal:
        raise CorpusPromptSourceError(refusal)
    return AgenticSourceSpec(episode)


def _owned_position(job: JobSpec, prompt_index: int) -> int:
    """The SOURCE index, or a refusal naming the job's own bounds. The index is
    already a row of the source: a job starting at S owns rows [S, S+N)."""
    position = int(prompt_index)
    if not job.owns(position):
        owned = (
            f"owns source rows [{job.prompt_start}, {job.prompt_end})"
            if job.prompt_start
            else f"has {job.prompt_count} prompts"
        )
        raise CorpusPromptSourceError(
            f"job {job.job_id!r} {owned}; {position} is outside it"
        )
    return position


def _declared_prompt_template_id(prompt_source: str, profile: Any | None) -> str:
    """The id of the prompt template a profile renders this environment with.

    ``None`` means the active profile, which under task isolation IS the corpus
    task's contract. A profile id is accepted too, so `jobs create` can ask
    about the contract it is declaring rather than the one its own process
    happens to run.
    """
    from reliquary.protocol import profiles

    if profile is None:
        resolved = profiles.ACTIVE_PROTOCOL_PROFILE
    elif isinstance(profile, str):
        resolved = profiles.resolve_protocol_profile(profile)
    else:
        resolved = profile
    profile_id = getattr(resolved, "profile_id", "?")
    try:
        environment_profile = resolved.environments[prompt_source]
    except KeyError:
        raise CorpusPromptSourceError(
            f"profile {profile_id!r} declares no environment {prompt_source!r}, "
            "so it says nothing about how that source's prompts are rendered"
        ) from None
    template = getattr(environment_profile, "prompt_template", None)
    if template is None:
        # Legacy profiles leave the prompt to environment-local concatenation,
        # which has no id: there would be nothing for the manifest to name and
        # nothing to check it against.
        raise CorpusPromptSourceError(
            f"profile {profile_id!r} declares no prompt template for "
            f"{prompt_source!r}, so its prompts have no rendering rule a "
            "manifest could pin"
        )
    return template.template_id


def resolve_prompt_source(
    prompt_source: str,
    *,
    environments: Mapping[str, Any] | None = None,
    renderer_id: str | None = None,
    profile: Any | None = None,
    episode: Any | None = None,
) -> Any:
    """The environment spec a prompt source names, or a named refusal.

    Separate from building it, because `jobs create` applies the same rule: a
    job whose source cannot be rendered refuses every submission it is ever
    paid for, and the operator should learn that at declaration rather than
    from a reject-reason counter.

    ``renderer_id`` is the manifest's, and for a single-turn source it is
    checked rather than trusted. Which of the two is authoritative has one
    answer: the PROFILE is, because the environment renders its own rows
    through it (`get_problem` -> `render_active_prompt`) and the manifest has
    no say in that. So the manifest may only NAME that rendering, and a
    manifest that names another one is refused here -- at declaration against
    the contract being declared, and again wherever the job is served, against
    the profile that validator actually runs. Two sources of truth for what the
    miner was asked cannot be left to agree by construction.
    """
    from reliquary.eval.prompt_source import EvalSetSpec, is_eval_source
    from reliquary.protocol.agentic_source import AGENTIC_SWE_ENVIRONMENT

    if prompt_source == AGENTIC_SWE_ENVIRONMENT or episode is not None:
        return _resolve_agentic(prompt_source, renderer_id, episode)
    if is_eval_source(prompt_source):
        # An eval set's rows are already rendered by its catalog template; only
        # the model's own chat template wraps them.
        if renderer_id not in CHAT_TEMPLATE_RENDERERS:
            raise CorpusPromptSourceError(
                f"an eval-set prompt source renders through the model's chat template, "
                f"not {renderer_id!r}"
            )
        try:
            return EvalSetSpec(prompt_source)
        except ValueError as exc:
            raise CorpusPromptSourceError(str(exc)) from exc
    specs = ENVIRONMENT_SPECS if environments is None else environments
    try:
        spec = specs[prompt_source]
    except KeyError:
        raise CorpusPromptSourceError(
            f"prompt source {prompt_source!r} is not an installed environment"
        ) from None
    mode = getattr(spec, "interaction_mode", None)
    if mode == "episode":
        # An episode job's renderer IS its manifest's: both sides build it from
        # `renderer_id` and render through it, so there is no second authority
        # to disagree with.
        return spec
    if mode != "single_turn":
        raise CorpusPromptSourceError(
            f"prompt source {prompt_source!r} is {mode!r}, which is neither an "
            "episode environment nor a single-turn one"
        )
    if renderer_id is None:
        raise CorpusPromptSourceError(
            f"prompt source {prompt_source!r} is single-turn, so resolving it "
            "needs the job's renderer_id: without it the profile's rendering "
            "would go unchecked, which is the disagreement this refuses"
        )
    declared = _declared_prompt_template_id(prompt_source, profile)
    if renderer_id in CHAT_TEMPLATE_RENDERERS:
        # The model's own template wraps the row the contract rendered, so the
        # contract must still render it; the template itself is pinned by the
        # checkpoint revision, not by the contract.
        return spec
    if renderer_id != declared:
        raise CorpusPromptSourceError(
            f"prompt source {prompt_source!r} renders through prompt template "
            f"{declared!r}, but the job declares renderer {renderer_id!r}; a "
            "job whose renderer is not the one its prompts are rendered with "
            "fails fidelity on every submission it is ever paid for"
        )
    return spec


def renderer_for_job(
    job: JobSpec,
    encode,
    *,
    environments: Mapping[str, Any] | None = None,
    profile: Any | None = None,
    tokenizer: Any | None = None,
) -> Any:
    """The renderer this job's prompts are compared through.

    The mode decides it, not the caller: an episode job renders through the
    renderer its manifest names, while a single-turn job's rows arrive already
    rendered and the only faithful renderer is the one that changes nothing.
    """
    from reliquary.environment.agentic.renderers import renderer_for

    spec = resolve_prompt_source(
        job.prompt_source,
        environments=environments,
        renderer_id=job.renderer_id,
        profile=profile,
        episode=job.episode,
    )
    if getattr(spec, "interaction_mode", None) == "agentic":
        return EpisodePromptRenderer()
    if getattr(spec, "interaction_mode", None) == "episode":
        return renderer_for(job.renderer_id, encode)
    if job.renderer_id in CHAT_TEMPLATE_RENDERERS:
        if tokenizer is None:
            raise CorpusPromptSourceError(
                f"job {job.job_id!r} renders through the model's chat template, "
                "so building its renderer needs the checkpoint's tokenizer"
            )
        return ChatTemplatePromptRenderer(
            tokenizer, thinking=CHAT_TEMPLATE_RENDERERS[job.renderer_id]
        )
    return SingleTurnPromptRenderer()


def prompt_job_for_spec(
    job: JobSpec,
    *,
    environments: Mapping[str, Any] | None = None,
    profile: Any | None = None,
) -> EnvironmentPromptJob | SingleTurnPromptJob | AgenticPromptJob:
    """Resolve a job's prompt source to the rows a fidelity check needs.

    Builds the environment, which for a real source reads a dataset — so
    callers hold the result for the life of the job rather than per request.
    """
    spec = resolve_prompt_source(
        job.prompt_source,
        environments=environments,
        renderer_id=job.renderer_id,
        profile=profile,
        episode=job.episode,
    )
    agentic = getattr(spec, "interaction_mode", None) == "agentic"
    try:
        # An episode job's source is its own: built from the job's row map.
        environment = spec.create(job) if agentic else spec.create()
        rows = len(environment)
    except CorpusPromptSourceError:
        raise
    except Exception as exc:
        # A missing corpus directory or a broken wheel would otherwise reach
        # the handler as a bare 500, which is the anonymous failure the named
        # ledger and manifest errors already removed.
        raise CorpusPromptSourceError(
            f"prompt source {job.prompt_source!r} could not be built for job "
            f"{job.job_id!r}: {type(exc).__name__}: {exc}"
        ) from exc
    if rows < job.prompt_end:
        raise CorpusPromptSourceError(
            f"job {job.job_id!r} claims {job.prompt_count} prompts"
            + (f" from row {job.prompt_start} (through row {job.prompt_end})"
               if job.prompt_start else "")
            + f" but {job.prompt_source!r} has {rows}"
        )
    if agentic:
        return AgenticPromptJob(job, environment)
    if getattr(spec, "interaction_mode", None) == "episode":
        return EnvironmentPromptJob(job, environment)
    return SingleTurnPromptJob(job, environment)


class PromptFidelity:
    """Spec §7's prompt-fidelity check, bound to a job's renderer and source.

    Bound here because this is the only place that holds both halves the check
    needs: the job's renderer and the environment its prompt source names.
    """

    __slots__ = ("_renderer", "_prompt_job_for", "_jobs", "_max_jobs", "_lock")

    def __init__(
        self,
        *,
        renderer: Renderer,
        prompt_job_for,
        max_jobs: int = MAX_RESOLVED_PROMPT_SOURCES,
    ) -> None:
        self._renderer = renderer
        self._prompt_job_for = prompt_job_for
        self._jobs: OrderedDict[str, Any] = OrderedDict()
        self._max_jobs = max_jobs
        self._lock = asyncio.Lock()

    async def __call__(
        self, rendered: str, *, job: JobSpec, prompt_index: int
    ) -> CheckResult:
        prompts = await self._prompt_job(job)
        # The comparison itself is a render and a string equality, so it stays
        # on the loop; only the build behind it does not.
        return check_prompt_fidelity(
            rendered,
            job=prompts,
            prompt_index=prompt_index,
            renderer=self._renderer,
        )

    async def _prompt_job(self, job: JobSpec):
        cached = self._jobs.get(job.job_id)
        if cached is not None:
            self._jobs.move_to_end(job.job_id)
            return cached
        # Resolving a source BUILDS its environment, and a dataset-backed one
        # reads from disk: doing that on the loop would stall every other
        # request this validator is serving, which is how `/state` froze once.
        async with self._lock:
            # Re-checked under the lock, so two first submissions for one job
            # build it once rather than racing.
            cached = self._jobs.get(job.job_id)
            if cached is not None:
                self._jobs.move_to_end(job.job_id)
                return cached
            cached = await asyncio.to_thread(self._prompt_job_for, job)
            self._jobs[job.job_id] = cached
            while len(self._jobs) > self._max_jobs:
                # Eviction costs one rebuild and never correctness: resolution
                # is a pure function of the manifest.
                self._jobs.popitem(last=False)
        return cached


# --------------------------------------------------------------------------
# The ledgers
# --------------------------------------------------------------------------


_SEGMENT_ID_RE = re.compile(r"^[0-9a-f]{64}$")


class SegmentRef(NamedTuple):
    """A sealed segment as a ledger names it: its content hash and size."""

    id: str
    count: int


@dataclass
class LedgerState:
    """One ledger version, parsed. ``pending`` is this state's own copy; the
    segments' contents live in a ``SeenIndex``."""

    schema: str
    slots: SlotLedger
    cursors: CursorLedger
    pending: set[str]
    segments: tuple[SegmentRef, ...]
    records: tuple[dict[str, Any], ...] = ()


def _record_refs(job: JobSpec, value: Any) -> tuple[dict[str, Any], ...]:
    if not isinstance(value, list):
        raise LedgerSnapshotError(f"job {job.job_id!r} has no pending record list")
    refs = []
    for ref in value:
        if (not isinstance(ref, dict) or set(ref) != {"submission_id", "sha256", "received_at"}
                or not all(isinstance(ref[k], str) and _SEGMENT_ID_RE.fullmatch(ref[k])
                           for k in ("submission_id", "sha256"))
                or isinstance(ref["received_at"], bool)
                or not isinstance(ref["received_at"], (int, float))
                or not math.isfinite(ref["received_at"]) or ref["received_at"] < 0):
            raise LedgerSnapshotError(f"job {job.job_id!r} has an invalid pending record")
        refs.append(dict(ref))
    if len({ref["submission_id"] for ref in refs}) != len(refs):
        raise LedgerSnapshotError(f"job {job.job_id!r} repeats a pending record")
    return tuple(refs)


def _digest_list(job: JobSpec, field: str, value: Any, *, unique: bool) -> list[str]:
    if not isinstance(value, (list, tuple)) or any(
        not isinstance(digest, str) for digest in value
    ):
        raise LedgerSnapshotError(
            f"job {job.job_id!r} has a {field} list that is not a list of digests"
        )
    if unique and len(set(value)) != len(value):
        raise LedgerSnapshotError(f"job {job.job_id!r} repeats a digest in {field}")
    return list(value)


def _segment_refs(job: JobSpec, value: Any) -> tuple[SegmentRef, ...]:
    if not isinstance(value, (list, tuple)):
        raise LedgerSnapshotError(f"job {job.job_id!r} has seen_segments that is not a list")
    refs = []
    for item in value:
        count = item.get("count") if isinstance(item, Mapping) else None
        if (
            not isinstance(item, Mapping)
            or set(item) != {"id", "count"}
            or not isinstance(item["id"], str)
            or not _SEGMENT_ID_RE.match(item["id"])
            or type(count) is not int
            or count < 1
        ):
            raise LedgerSnapshotError(
                f"job {job.job_id!r} has a seen segment reference that is not one: {item!r}"
            )
        refs.append(SegmentRef(item["id"], count))
    if len({ref.id for ref in refs}) != len(refs):
        # The same segment twice would count its digests twice (I3).
        raise LedgerSnapshotError(f"job {job.job_id!r} names a seen segment twice")
    return tuple(refs)


def rebuild_ledgers(job: JobSpec, snapshot: Any) -> LedgerState:
    """The stored snapshot as live ledgers, or a named refusal.

    Rebuilt fresh on every attempt, because ``admit()`` mutates what it is
    given: a write that loses its compare-and-swap must not leave a consumed
    slot behind in the copy the retry then admits against. A v1 object reads
    as all of its seen set pending and no segments.
    """
    if not isinstance(snapshot, Mapping):
        raise LedgerSnapshotError(
            f"job {job.job_id!r} has a ledger object that is not an object"
        )
    # Absent on the empty read that precedes a job's first write, and on any
    # object written before the marker existed.
    schema = snapshot.get("schema", LEDGER_SCHEMA_V1)
    fields = LEDGER_FIELDS.get(schema) if isinstance(schema, str) else None
    if fields is None:
        raise LedgerSnapshotError(
            f"job {job.job_id!r} has ledgers under schema {schema!r}, "
            f"not one of {sorted(LEDGER_FIELDS)}"
        )
    unknown = sorted(set(snapshot) - fields)
    if unknown:
        raise LedgerSnapshotError(
            f"job {job.job_id!r} has ledger fields this binary cannot read "
            f"under {schema!r}: {unknown}"
        )
    try:
        slots = SlotLedger.from_snapshot(
            job.prompt_count,
            job.slots_per_prompt,
            snapshot.get("slots") or {},
            prompt_start=job.prompt_start,
            failed=snapshot.get("failed") or {},
        )
        cursors = CursorLedger.from_snapshot(snapshot.get("cursors") or {})
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise LedgerSnapshotError(
            f"job {job.job_id!r} has an unusable ledger snapshot: {exc}"
        ) from exc
    if schema == LEDGER_SCHEMA_V1:
        seen = _digest_list(job, "seen-digest", snapshot.get("seen") or [], unique=False)
        return LedgerState(schema, slots, cursors, set(seen), ())
    for field in ("seen_pending", "seen_segments"):
        if field not in snapshot:
            # Missing would silently read as a smaller seen set.
            raise LedgerSnapshotError(f"job {job.job_id!r} has v2 ledgers without {field}")
    pending = _digest_list(job, "seen_pending", snapshot["seen_pending"], unique=True)
    return LedgerState(
        schema, slots, cursors, set(pending), _segment_refs(job, snapshot["seen_segments"]),
        _record_refs(job, snapshot.get("pending_records")) if schema == LEDGER_SCHEMA_V3 else (),
    )


def ledger_snapshot(
    slots: SlotLedger,
    cursors: CursorLedger,
    pending: Iterable[str],
    segments: Sequence[SegmentRef] = (),
    *, pending_records: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """The JSON-native v2 form the store persists. Prompt indices are
    stringified here rather than by the encoder, so a snapshot compares equal
    to the one that comes back out of the bucket."""
    snapshot = {
        "schema": LEDGER_SCHEMA_V3 if pending_records is not None else LEDGER_SCHEMA_V2,
        "slots": {str(index): count for index, count in slots.snapshot().items()},
        "cursors": cursors.snapshot(),
        "seen_pending": sorted(pending),
        "seen_segments": [{"id": ref.id, "count": ref.count} for ref in segments],
    }
    failed = slots.failed_snapshot()
    if failed:
        snapshot["failed"] = {str(index): count for index, count in failed.items()}
    if pending_records is not None:
        snapshot["pending_records"] = sorted((dict(ref) for ref in pending_records),
                                              key=lambda ref: ref["submission_id"])
    return snapshot


async def record_prompt_failure(store: Any, job: JobSpec, prompt_index: int,
                                submission_id: str, *, slot: int | None = None, hotkey: str | None = None,
                                attempts: int = DEFAULT_WRITE_ATTEMPTS) -> bool | None:
    """An eval job's submission failed its audit: record it in the ledger
    (idempotent per submission), which reopens the prompt's slot until its
    attempts run out. True: reopened; False: exhausted; None: already recorded.
    ``slot`` and ``hotkey`` (a forced-draw job): the draw slot reopens with its own draw.
    Compare-and-swap against the route's own writes, which retry on conflict."""
    outcomes = await record_prompt_failures(store, job, [(prompt_index, submission_id, slot, hotkey)],
                                            attempts=attempts)
    return outcomes[submission_id]


async def record_prompt_failures(store: Any, job: JobSpec,
                                 failures: Sequence[tuple[int, str, int | None, str | None]],
                                 *, attempts: int = DEFAULT_WRITE_ATTEMPTS) -> dict[str, bool | None]:
    """Each (prompt, submission, slot, hotkey) recorded in one ledger write, all or none: a forfeit voids
    thousands at once, and each written alone races the front. Per submission, ``record_prompt_failure``'s
    outcome. Nothing is written when every one was already recorded."""
    from reliquary.eval.prompt_source import is_eval_source

    if not (is_eval_source(job.prompt_source) or has_draw(job)):
        # Any other job's slots are consumed for good: a free-sampling generation order's included. A draw
        # job's failed slot reopens with its own draw, so what it delivers never depends on what failed.
        raise ValueError(f"job {job.job_id!r} is neither an eval nor a draw job: its slots never reopen")
    if not failures:
        return {}
    for _ in range(attempts):
        snapshot, etag = await store.read_ledgers(job.job_id)
        state = await asyncio.to_thread(rebuild_ledgers, job, snapshot)
        if snapshot and state.schema not in (LEDGER_SCHEMA_V2, LEDGER_SCHEMA_V3):
            raise LedgerSnapshotError(f"job {job.job_id!r} ledgers are not v2")
        outcomes = {submission_id: state.slots.record_failure(prompt_index, submission_id, slot=slot, hotkey=hotkey)
                    for prompt_index, submission_id, slot, hotkey in failures}
        if all(outcome is None for outcome in outcomes.values()):
            return outcomes
        after = ledger_snapshot(state.slots, state.cursors, state.pending, state.segments,
                                pending_records=state.records if state.schema == LEDGER_SCHEMA_V3 else None)
        try:
            await store.write_ledgers(job.job_id, after, etag)
        except CorpusStoreConflict:
            continue
        return outcomes
    raise CorpusStoreConflict(f"job {job.job_id!r}: {len(failures)} failure(s), the first "
                              f"{failures[0][1][:12]}, kept losing their ledger race")


async def exhaust_draw_slots(store: Any, job: JobSpec, slots: Sequence[tuple[int, int]],
                             *, attempts: int = DEFAULT_WRITE_ATTEMPTS) -> int:
    """Exhaust these draw slots in the ledger (``SlotLedger.exhaust_slot``), in one compare-and-swap write: slots
    no miner can serve, so the job completes without them. How many changed."""
    if not slots:
        return 0
    for _ in range(attempts):
        snapshot, etag = await store.read_ledgers(job.job_id)
        state = await asyncio.to_thread(rebuild_ledgers, job, snapshot)
        changed = sum(1 for prompt, slot in slots if job.owns(prompt) and state.slots.exhaust_slot(prompt, slot))
        if not changed:
            return 0
        after = ledger_snapshot(state.slots, state.cursors, state.pending, state.segments,
                                pending_records=state.records if state.schema == LEDGER_SCHEMA_V3 else None)
        try:
            await store.write_ledgers(job.job_id, after, etag)
        except CorpusStoreConflict:
            continue
        return changed
    raise CorpusStoreConflict(f"job {job.job_id!r}: {len(slots)} unservable slot(s) kept losing their ledger race")


async def recorded_failure_ids(store: Any, job: JobSpec) -> set[str]:
    """The submission id prefixes (the first 12 hex, as ``SlotLedger`` keys a failure) the job's ledger records
    as failed, on any prompt."""
    from reliquary.corpus.slots import _failure_id

    snapshot, _ = await store.read_ledgers(job.job_id)
    slots = (await asyncio.to_thread(rebuild_ledgers, job, snapshot)).slots
    return {_failure_id(entry) for entries in slots.failed_snapshot().values() for entry in entries}


def draw_failure_slot(record: Mapping[str, Any]) -> dict[str, Any]:
    """The draw slot (the submission's cursor) and hotkey a failed forced-draw record names, for
    ``record_prompt_failure``; empty for a record that lacks them (it then reopens capacity only)."""
    cursor, hotkey = record.get("cursor"), record.get("hotkey")
    if isinstance(cursor, bool) or not isinstance(cursor, int) or not isinstance(hotkey, str) or not hotkey:
        return {}
    return {"slot": cursor, "hotkey": hotkey}


def draw_seen_keys(prompt_index: int, cursor: int, digests: Sequence[str],
                   extra: Sequence[str] = ()) -> Callable[[SlotLedger], list[str]]:
    """What a forced-draw submission's accept adds to the seen set, at the attempt its slot is at in the turn:
    its salted completion digests, ``extra`` keys (a sandbox session's) and the slot key."""
    def keys(slots: SlotLedger) -> list[str]:
        attempt = slots.slot_attempt(prompt_index, cursor)
        return [*attempt_digests(prompt_index, cursor, attempt, digests), *extra,
                slot_key(prompt_index, cursor, attempt)]
    return keys


def seal_chunks(digests: Iterable[str], segment_max: int = SEGMENT_MAX) -> list[list[str]]:
    """Sorted, unique chunks of at most ``segment_max`` digests, each one a
    segment body."""
    ordered = sorted(set(digests))
    return [ordered[i:i + segment_max] for i in range(0, len(ordered), segment_max)]


async def _all_or_cancel(awaitables: Iterable[Awaitable[Any]]) -> list[Any]:
    """``gather``, except that the first failure cancels and awaits the rest,
    so no segment call outlives the request and no exception goes unretrieved."""
    from reliquary.shared.async_tasks import gather_owned

    return await gather_owned(awaitables)


class SeenIndex:
    """The union of the segments one ledger version names, held in memory.

    Segments never change, so their contents are cached forever; the digest
    map is built only from the references a ledger version actually carries,
    so an orphan segment (sealed, then its ledger write lost) never counts.
    Callers serialize ``ensure`` against the reads that follow it.
    """

    def __init__(
        self, store: Any, job_id: str, *, parallelism: int = SEGMENT_PARALLELISM
    ) -> None:
        self._store = store
        self._job_id = job_id
        self._parallelism = parallelism
        self._contents: dict[str, tuple[str, ...]] = {}
        self._refs: tuple[SegmentRef, ...] = ()
        self._owner: dict[str, str] = {}

    def __contains__(self, digest: object) -> bool:
        return digest in self._owner

    def __len__(self) -> int:
        return len(self._owner)

    def __iter__(self):
        return iter(self._owner)

    @property
    def refs(self) -> tuple[SegmentRef, ...]:
        return self._refs

    def remember(self, segment_id: str, digests: Sequence[str]) -> None:
        """Contents this process just sealed, so a later ``ensure`` needs no
        GET. Not counted until a ledger version names the segment."""
        self._contents.setdefault(segment_id, tuple(digests))

    def check_pending(self, pending: Iterable[str]) -> None:
        """I3 between pending and the segments: a digest in both is corrupt."""
        for digest in pending:
            if digest in self._owner:
                raise LedgerSnapshotError(
                    f"job {self._job_id!r} has digest {digest[:12]} both pending "
                    f"and in segment {self._owner[digest][:12]}"
                )

    async def ensure(self, refs: Sequence[SegmentRef]) -> None:
        """Make the index hold exactly ``refs``. Raises ``LedgerSnapshotError``
        on a missing, altered, miscounted or overlapping segment (I2, I3),
        leaving the index as it was; transport errors propagate."""
        refs = tuple(refs)
        if refs == self._refs:
            return
        extends = refs[: len(self._refs)] == self._refs
        todo = refs[len(self._refs):] if extends else refs
        await self._load([ref.id for ref in todo if ref.id not in self._contents])
        base = self._owner if extends else {}
        added = await asyncio.to_thread(self._merge, base, todo)
        if extends:
            self._owner.update(added)
        else:
            self._owner = added
        self._refs = refs

    async def _load(self, ids: list[str]) -> None:
        if not ids:
            return
        gate = asyncio.Semaphore(self._parallelism)

        async def one(segment_id: str) -> None:
            async with gate:
                try:
                    digests = await self._store.read_seen_segment(self._job_id, segment_id)
                except CorpusSegmentCorrupt as exc:
                    raise LedgerSnapshotError(str(exc)) from exc
            self._contents[segment_id] = tuple(digests)

        await _all_or_cancel(one(segment_id) for segment_id in ids)

    def _merge(
        self, base: Mapping[str, str], refs: Sequence[SegmentRef]
    ) -> dict[str, str]:
        added: dict[str, str] = {}
        for ref in refs:
            digests = self._contents[ref.id]
            if len(digests) != ref.count:
                raise LedgerSnapshotError(
                    f"job {self._job_id!r} seen segment {ref.id[:12]} holds "
                    f"{len(digests)} digests, its reference says {ref.count}"
                )
            for digest in digests:
                if digest in base or digest in added:
                    raise LedgerSnapshotError(
                        f"job {self._job_id!r} has digest {digest[:12]} in two seen segments"
                    )
                added[digest] = ref.id
        return added


class SeenView(AbstractSet):
    """Pending plus the index, as the one set ``admit`` reads. Nothing is
    copied: ``check_duplicates`` only asks membership."""

    __slots__ = ("_index", "_pending")

    def __init__(self, index: Any, pending: AbstractSet[str]) -> None:
        self._index = index
        self._pending = pending

    def __contains__(self, digest: object) -> bool:
        return digest in self._pending or digest in self._index

    def __len__(self) -> int:
        return len(self._pending) + len(self._index)

    def __iter__(self):
        yield from self._pending
        yield from self._index


@dataclass(eq=False)
class _TurnEntry:
    """One submission or skip waiting for, then inside, a ledger turn."""

    job: JobSpec
    # Decides against (slots, cursors, seen), mutating the ledgers as `admit`
    # and `skip` do; returns the verdict.
    decide: Callable[[SlotLedger, CursorLedger, AbstractSet[str]], Verdict]
    # What an accept adds to the seen set: a submission's digests, a skip none. A forced-draw submission's depend
    # on its slot's attempt, read in the turn: a callable of the slot ledger (``draw_seen_keys``).
    digests: Sequence[str] | Callable[[SlotLedger], Sequence[str]]
    future: asyncio.Future
    enqueued: float
    # Run once the verdict is in, by a task the HTTP handler cannot cancel.
    settled: Callable[["_TurnResult"], Awaitable[None]] | None = None
    # Run instead of `settled` when the entry gets no verdict at all (withdrawn
    # before a turn took it, or its turn failed).
    abandoned: Callable[[], Awaitable[None]] | None = None
    taken: bool = False
    finisher: asyncio.Task | None = None
    record_ref: dict[str, Any] | None = None
    record: dict[str, Any] | None = None


class _TurnResult(NamedTuple):
    # None when the ledgers stayed contended over every attempt.
    verdict: Verdict | None
    attempts: int
    batch: int
    timing: dict[str, float]


class TurnPlan(NamedTuple):
    # Per entry: its verdict, or the exception its decision raised.
    outcomes: list
    # The ledger to write without the segments `chunks` will add, or None when
    # no entry moved anything.
    after: dict[str, Any] | None
    # Segment bodies to seal, in the order the sequential path sealed them.
    chunks: list[list[str]]
    slots: SlotLedger


def plan_turn(
    job: JobSpec,
    state: LedgerState,
    snapshot: Any,
    entries: Sequence[Any],
    seen_index: Any,
    *,
    seal_threshold: int = SEAL_THRESHOLD,
    segment_max: int = SEGMENT_MAX,
) -> TurnPlan:
    """Decide ``entries`` in order against one ledger read, exactly as one
    turn each would have: each sees the ledgers the ones before it left, and a
    seal happens after the same entry and over the same digests it would have.
    Pure and CPU-bound; ``state`` is consumed (rebuilt from ``snapshot``)."""
    outcomes: list = [None] * len(entries)
    failed: set[int] = set()
    while True:
        slots, cursors, pending = state.slots, state.cursors, state.pending
        record_refs = {ref["submission_id"]: ref for ref in state.records}
        # Sealed earlier in this turn: seen exactly as if a ledger named them.
        sealed: set[str] = set()
        chunks: list[list[str]] = []
        moved = False
        for position, entry in enumerate(entries):
            if position in failed:
                continue
            # `consume` is the only slot mutator `admit` and `skip` reach, and
            # it always bumps `filled`, so this sees any slot that moved.
            before = (slots.filled, cursors.snapshot())
            try:
                verdict = entry.decide(slots, cursors, SeenView(SeenView(seen_index, sealed), pending))
            except Exception as exc:
                # It fails alone; the ones before it are decided again on a
                # fresh copy, since it may have moved the ledgers half way.
                outcomes[position] = exc
                failed.add(position)
                break
            outcomes[position] = verdict
            if verdict.accepted:
                # `admit` reads `seen`, it does not grow it: recording what was
                # paid for is the caller's half of the duplicate check.
                pending.update(entry.digests(slots) if callable(entry.digests) else entry.digests)
                ref = getattr(entry, "record_ref", None)
                if ref is not None:
                    if ref["submission_id"] in record_refs and record_refs[ref["submission_id"]] != ref:
                        raise LedgerSnapshotError("accepted record reference cannot be replaced")
                    record_refs[ref["submission_id"]] = ref
            elif (slots.filled, cursors.snapshot()) == before:
                # A refusal that moved nothing costs no write.
                continue
            moved = True
            if len(pending) >= seal_threshold:
                chunks.extend(seal_chunks(pending, segment_max))
                sealed.update(pending)
                pending = set()
        else:
            if not moved:
                return TurnPlan(outcomes, None, [], slots)
            return TurnPlan(
                outcomes, ledger_snapshot(slots, cursors, pending, state.segments,
                    pending_records=tuple(record_refs.values())
                    if state.schema == LEDGER_SCHEMA_V3 or record_refs else None), chunks, slots
            )
        state = rebuild_ledgers(job, snapshot)


async def _write_segments(
    store: Any, job_id: str, chunks: Sequence[Sequence[str]], parallelism: int
) -> list[SegmentRef]:
    gate = asyncio.Semaphore(parallelism)

    async def one(chunk: Sequence[str]) -> SegmentRef:
        async with gate:
            return SegmentRef(await store.write_seen_segment(job_id, chunk), len(chunk))

    return await _all_or_cancel(one(chunk) for chunk in chunks)


# Migration and downgrade race at most one other writer; past this many lost
# compare-and-swaps something keeps rewriting the ledger and a human should look.
LEDGER_REWRITE_ATTEMPTS = 8


async def ensure_ledgers_v2(
    store: Any,
    job: JobSpec,
    *,
    segment_max: int = SEGMENT_MAX,
    parallelism: int = SEGMENT_PARALLELISM,
) -> str:
    """Rewrite a v1 ledger as v2: back it up (create-only, first one kept),
    seal its whole seen set, then swap the ledger under its ETag. Returns
    "absent", "v2" (nothing to do) or "migrated". A conflict re-reads and
    starts again; a chunk whose content is unchanged gets the same name, so
    its segment is not written twice."""
    for _ in range(LEDGER_REWRITE_ATTEMPTS):
        snapshot, etag = await store.read_ledgers(job.job_id)
        if etag is None:
            return "absent"
        state = await asyncio.to_thread(rebuild_ledgers, job, snapshot)
        if state.schema in (LEDGER_SCHEMA_V2, LEDGER_SCHEMA_V3):
            return "v3" if state.schema == LEDGER_SCHEMA_V3 else "v2"
        await store.write_ledgers_backup(job.job_id, snapshot)
        chunks = await asyncio.to_thread(seal_chunks, state.pending, segment_max)
        refs = await _write_segments(store, job.job_id, chunks, parallelism)
        after = ledger_snapshot(state.slots, state.cursors, (), refs)
        try:
            await store.write_ledgers(job.job_id, after, etag)
        except CorpusStoreConflict:
            continue
        logger.info(
            "corpus ledgers for %s migrated to v2: %d digests in %d segments",
            job.job_id, len(state.pending), len(refs),
        )
        return "migrated"
    raise CorpusStoreConflict(f"ledgers of {job.job_id!r} kept changing during migration")


# How long startup waits on the migration and the segment load before serving
# anyway; the route then migrates inline and loads what the index lacks.
STARTUP_LEDGER_TIMEOUT_SECONDS = 120.0


async def migrate_ledgers_at_startup(
    store: Any, job: JobSpec, *, timeout: float = STARTUP_LEDGER_TIMEOUT_SECONDS
) -> SeenIndex:
    """``ensure_ledgers_v2`` before a route serves, then the segments the
    ledger names loaded into the index handed to that route, so its first
    submission does not load them under the ledger lock.

    Best effort: the route migrates a v1 ledger inline on its first write and
    loads whatever the index lacks, and a corrupt or unreachable ledger is
    answered there by name, so a failure here must not keep the validator down.
    """
    index = SeenIndex(store, job.job_id)

    async def prepare() -> str:
        outcome = await ensure_ledgers_v2(store, job)
        snapshot, _ = await store.read_ledgers(job.job_id)
        state = await asyncio.to_thread(rebuild_ledgers, job, snapshot)
        await index.ensure(state.segments)
        return outcome

    try:
        outcome = await asyncio.wait_for(prepare(), timeout)
    except asyncio.TimeoutError:
        logger.warning(
            "corpus ledgers for %s: startup preparation timed out after %.0f s; "
            "the route migrates and loads on its first submission",
            job.job_id, timeout,
        )
        return index
    except Exception:
        logger.exception("corpus ledgers for %s could not be prepared at startup", job.job_id)
        return index
    logger.info(
        "corpus ledgers for %s at startup: %s, %d sealed digests loaded",
        job.job_id, outcome, len(index),
    )
    return index


async def _loaded(store: Any, job: JobSpec) -> tuple[dict, str | None, LedgerState, SeenIndex]:
    """The ledger, parsed, with every segment it names loaded and checked
    (I2, I3). Raises ``LedgerSnapshotError`` on any violation."""
    snapshot, etag = await store.read_ledgers(job.job_id)
    state = await asyncio.to_thread(rebuild_ledgers, job, snapshot)
    index = SeenIndex(store, job.job_id)
    await index.ensure(state.segments)
    index.check_pending(state.pending)
    return snapshot, etag, state, index


async def downgrade_ledgers_v1(store: Any, job: JobSpec) -> str:
    """Rewrite a v2 ledger as v1 with its full seen set, under its ETag, so a
    pre-v2 image can serve the job again. Run with every validator stopped.
    Returns "absent", "v1" (nothing to do) or "downgraded"; segments stay in
    the bucket for a later re-migration."""
    for _ in range(LEDGER_REWRITE_ATTEMPTS):
        _, etag, state, index = await _loaded(store, job)
        if etag is None:
            return "absent"
        if state.schema == LEDGER_SCHEMA_V1:
            return "v1"
        if state.records:
            raise LedgerSnapshotError("pending accepted records must be recovered before downgrade")
        base = ledger_snapshot(state.slots, state.cursors, ())
        v1 = {
            "schema": LEDGER_SCHEMA_V1,
            "slots": base["slots"],
            "cursors": base["cursors"],
            "seen": await asyncio.to_thread(sorted, set(index) | state.pending),
        }
        try:
            await store.write_ledgers(job.job_id, v1, etag)
        except CorpusStoreConflict:
            continue
        return "downgraded"
    raise CorpusStoreConflict(f"ledgers of {job.job_id!r} kept changing during downgrade")


async def recover_pending_records(store: Any, records: Any, job: JobSpec, *,
                                  on_recovered=None) -> list[str]:
    """Materialize only bodies committed by the slot CAS; then clear matching refs.

    A failed publication or cleanup leaves the reference durable. Retrying
    verifies the same create-only canonical body; it never consumes another slot.
    """
    snapshot, _ = await store.read_ledgers(job.job_id)
    state = await asyncio.to_thread(rebuild_ledgers, job, snapshot)
    if not state.records:
        return []
    if records is None:
        raise LedgerSnapshotError("accepted record recovery has no record store")
    committed = {ref["submission_id"]: ref for ref in state.records}
    for sid, ref in committed.items():
        # This ref came from the actual ledger, not an uncommitted staged body.
        record = await records.promote_submission(job.job_id, ref)
        if (record.get("submission_id") != sid or record.get("job_id") != job.job_id
                or record.get("received_at") != ref["received_at"]):
            raise LedgerSnapshotError("published accepted record differs from its committed reference")
        if on_recovered is not None:
            on_recovered(sid)
    for _ in range(LEDGER_REWRITE_ATTEMPTS):
        current, etag = await store.read_ledgers(job.job_id)
        state = await asyncio.to_thread(rebuild_ledgers, job, current)
        remaining = []
        for ref in state.records:
            sid = ref["submission_id"]
            if sid in committed and ref != committed[sid]:
                raise LedgerSnapshotError("committed accepted record reference changed")
            if sid not in committed:
                remaining.append(ref)
        if len(remaining) == len(state.records):
            return list(committed)
        after = ledger_snapshot(state.slots, state.cursors, state.pending, state.segments,
                                pending_records=remaining)
        try:
            await store.write_ledgers(job.job_id, after, etag)
        except CorpusStoreConflict:
            continue
        return list(committed)
    raise CorpusStoreConflict("accepted record cleanup stayed contended")


async def verify_ledgers(store: Any, job: JobSpec) -> dict[str, Any]:
    """Sizes of the stored ledger, after checking every segment it names
    (I2, I3). ``problems`` names an I1 violation by count: each accepted
    submission consumed one slot and added ``sampling.n`` digests, so the
    seen set must hold exactly ``filled * n`` (a signed-sandbox job's accept also
    adds its session's seen key: ``filled * (n + 1)``)."""
    from reliquary.corpus.job import is_signed_sandbox
    from reliquary.infrastructure.corpus_job_store import _encode

    snapshot, etag, state, index = await _loaded(store, job)
    seen = len(index) + len(state.pending)
    expected = state.slots.filled * (job.sampling.n + (1 if is_signed_sandbox(job) else 0))
    problems = []
    if seen != expected:
        problems.append(
            f"seen holds {seen} digests but {state.slots.filled} filled slots "
            f"imply {expected}"
        )
    reader = getattr(store, "read_ledgers_backup", None)
    backup = (await reader(job.job_id)) is not None if reader is not None else None
    return {
        "job_id": job.job_id,
        "schema": state.schema if etag is not None else None,
        "etag": etag,
        "ledger_bytes": len(await asyncio.to_thread(_encode, dict(snapshot))),
        "filled": state.slots.filled,
        "prompts_touched": len(state.slots.snapshot()),
        "hotkeys": len(state.cursors.snapshot()),
        "pending": len(state.pending),
        "segments": len(state.segments),
        "seen": seen,
        "expected_seen": expected,
        "backup": backup,
        "problems": problems,
    }


# --------------------------------------------------------------------------
# The endpoint
# --------------------------------------------------------------------------


def refuse_unsigned_corpus_submissions(request: CorpusSubmissionRequest) -> bool:
    """Refuse every submission, because nothing can yet verify one.

    ``protocol/signatures.py`` binds a GRPO window envelope -- window, merkle
    root, drand round -- and carries no binding over a corpus submission's job,
    cursor or tokens; no miner signs one either. Until that binding exists this
    is what the mount wires in, so the route is reachable and unusable rather
    than open. Not a placeholder to be quietly replaced by ``True``: replacing
    it means writing the binding.

    Raises rather than returning False so the miner is told this validator
    cannot verify, not that its signature was wrong.
    """
    del request
    raise CorpusSignatureUnavailable(
        "this binary carries no corpus signature binding"
    )


def _refuse(
    reason: CorpusRejectReason, detail: Mapping[str, Any] | None = None
) -> CorpusSubmissionResponse:
    return CorpusSubmissionResponse(
        reason=reason, accepted=False, detail=dict(detail or {})
    )


def _respond(verdict: Verdict) -> CorpusSubmissionResponse:
    try:
        reason = CorpusRejectReason(verdict.reason)
    except ValueError:
        # A verdict the wire has no name for must not turn a submission the
        # ledgers have already recorded into a 500.
        logger.error("corpus verdict %r has no wire reason", verdict.reason)
        return CorpusSubmissionResponse(
            reason=CorpusRejectReason.MALFORMED_SUBMISSION,
            accepted=verdict.accepted,
            slots_remaining=verdict.slots_remaining,
            detail={**verdict.detail, "verdict": verdict.reason},
        )
    return CorpusSubmissionResponse(
        reason=reason,
        accepted=verdict.accepted,
        slots_remaining=verdict.slots_remaining,
        detail=dict(verdict.detail),
    )


def _refuse_skip(
    reason: CorpusRejectReason, detail: Mapping[str, Any] | None = None
) -> CorpusSkipResponse:
    return CorpusSkipResponse(reason=reason, skipped=False, detail=dict(detail or {}))


def _skip_refused(verdict: Verdict) -> CorpusSkipResponse:
    return CorpusSkipResponse(
        reason=CorpusRejectReason(verdict.reason),
        skipped=False,
        slots_remaining=verdict.slots_remaining,
        detail=dict(verdict.detail),
    )


def worst_case_body(job: JobSpec) -> int:
    """The largest honest submission body for ``job``, never below
    ``MIN_SUBMIT_BODY_BYTES`` (ruling P10). A single-turn job's is its n
    completions at about 24 JSON bytes a token, plus the rendered prompt and
    slack; an episode job's trajectory is bounded by the minimum."""
    if job.episode is not None:
        from reliquary.corpus.job import is_signed_sandbox
        from reliquary.protocol.corpus_submission import MAX_TRANSCRIPT_BYTES

        return MIN_SUBMIT_BODY_BYTES + (MAX_TRANSCRIPT_BYTES if is_signed_sandbox(job) else 0)
    sampling = job.sampling
    return max(MIN_SUBMIT_BODY_BYTES,
               sampling.n * sampling.max_new_tokens * 24 + MAX_RENDERED_PROMPT_CHARS + 64 * 1024)


def _capped_route(cap_for: Callable[[Request], int]) -> type[APIRoute]:
    """A route class whose ``.../submit`` routes refuse a body over
    ``cap_for(request)`` (413) before FastAPI parses it: by the declared
    length, and by counting a chunked body as it streams."""

    class CappedSubmitRoute(APIRoute):
        def get_route_handler(self):
            handler = super().get_route_handler()
            if not self.path.endswith("/submit"):
                return handler

            async def capped(request: Request) -> Response:
                cap = cap_for(request)
                declared = request.headers.get("content-length")
                if declared is not None and declared.isdigit() and int(declared) > cap:
                    return _body_too_large()
                chunks: list[bytes] = []
                received = 0
                async for chunk in request.stream():
                    received += len(chunk)
                    if received > cap:
                        return _body_too_large()
                    chunks.append(chunk)
                # Replay the chunks as received, held once; an empty final
                # message ends the body.
                pending = iter(chunks)

                async def feed() -> dict:
                    chunk = next(pending, None)
                    if chunk is None:
                        return {"type": "http.request", "body": b"", "more_body": False}
                    return {"type": "http.request", "body": chunk, "more_body": True}

                return await handler(Request(request.scope, feed))

            return capped

    return CappedSubmitRoute


def _retry_later(refusal) -> HTTPException:
    """A transient intake refusal (stale sandbox directory, a session whose other
    submission is in flight): retryable, nothing consumed."""
    return HTTPException(status_code=503, detail=refusal.reason,
                         headers={"Retry-After": str(int(refusal.retry_after))})


def _body_too_large() -> JSONResponse:
    return JSONResponse(status_code=413, content={"detail": "corpus_body_too_large"},
                        headers={"Connection": "close"})


def build_corpus_router(
    *,
    job_id: str,
    store: CorpusJobStore,
    tokenizer: Tokenizer,
    renderer: Renderer,
    verify_signature,
    verify_skip_signature=None,
    verify_lease_signature=None,
    prompt_job_for=prompt_job_for_spec,
    max_write_attempts: int = DEFAULT_WRITE_ATTEMPTS,
    records=None,
    on_accepted=None,
    proof_chunk_tokens: int | None = None,
    vocab_size: int | None = None,
    is_banned: Callable[[str], Awaitable[bool]] | None = None,
    registration: Callable[[str], Awaitable[str | None]] | None = None,
    suspect_until: Callable[[str], Awaitable[float | None]] | None = None,
    ledger_lock_timeout: float = LEDGER_LOCK_TIMEOUT_SECONDS,
    seal_threshold: int = SEAL_THRESHOLD,
    segment_max: int = SEGMENT_MAX,
    seen_index: SeenIndex | None = None,
    ledger_batch_max: int = LEDGER_BATCH_MAX,
    episode_intake=None,
    job: JobSpec | None = None,
    durable_records: bool | None = None,
    pending_record_arrivals: dict[str, float] | None = None,
    auction=None,
    lease_fault=None,
    lease_held: Callable[[], bool] | None = None,
    coldkey_of: Callable[[str], str | None] | None = None,
) -> APIRouter:
    """The corpus submission endpoint, over an already-bound job store.

    ``job_id`` is the job this validator is paid to serve — the one its task
    entry names. It is not a default: a router that would serve whatever job a
    submission names spends this task's bucket writes, and eventually this
    task's share, on work declared under somebody else's cap.

    ``is_banned`` is optional: a caller with no ban state to consult (a test,
    or a validator not yet wired to one) leaves every hotkey admitted.
    ``registration`` likewise: it answers None for a hotkey registered on the
    subnet, else ``corpus_registration.NOT_REGISTERED`` or ``UNAVAILABLE``.
    ``verify_skip_signature`` checks a skip's own binding; without one every
    skip is refused ``signature_unverifiable`` and miners generate as before.
    ``episode_intake`` checks an episode job's trajectories
    (``agentic_intake.EpisodeIntake``); an episode job without one answers 500.
    ``job`` (the spec this router serves, when the caller has it) sets the
    submit body cap, ``router.body_cap``; without it the minimum applies.
    ``auction`` (``corpus.token_auction.TokenAuction``) prices a draw job by auction: a lease goes only to a hotkey
    whose ask the round admits, carries the round's price, and only a slot the hotkey leased is accepted.
    ``lease_fault`` (``sandbox.corpus_lease_faults.corpus_lease_fault``) names a lease our side failed: it ends
    uncharged (``DrawLeases``' ``validator_fault``).
    ``coldkey_of`` (a hotkey's registration coldkey) names the operator a standing offer is kept under.
    """

    body_cap = worst_case_body(job) if job is not None else MIN_SUBMIT_BODY_BYTES
    router = APIRouter(route_class=_capped_route(lambda request: body_cap))
    router.body_cap = body_cap
    prompt_fidelity = PromptFidelity(renderer=renderer, prompt_job_for=prompt_job_for)
    # This process's submissions take turns on the ledger: interleaved, each
    # would read the same ETag and all but one would lose the compare-and-swap.
    ledger_lock = asyncio.Lock()
    # Group commit: what arrives while a turn runs waits for the next one, which
    # decides it in arrival order alongside the rest (`_commit_turns`).
    turn_queue: collections.deque[_TurnEntry] = collections.deque()
    committer: list[asyncio.Task] = []
    # Strong references to the post-turn tasks until they finish.
    finishing: set[asyncio.Task] = set()
    # Enable writers only after every ledger reader has v3 support. Existing
    # v3 refs are still readable and recoverable with the writer opt-in off.
    if durable_records is None:
        option = os.environ.get("RELIQUARY_CORPUS_DURABLE_RECORDS", "0")
        if option not in ("0", "1"):
            raise ValueError("RELIQUARY_CORPUS_DURABLE_RECORDS must be 0 or 1")
        durable_records = option == "1"
    if durable_records and (records is None or any(not callable(getattr(records, name, None))
            for name in ("stage_submission", "promote_submission", "read_submission"))):
        raise ValueError("durable admission requires staged record storage")
    record_arrivals = pending_record_arrivals if pending_record_arrivals is not None else {}
    active_records: collections.Counter = collections.Counter()
    announced: set[str] = set()
    record_lock = asyncio.Lock()

    # A draw job's light leases (``corpus.draw_leases``), one book per job; an auctioned job's survive a restart.
    leases_by_job: dict[str, Any] = {}
    # Leases are granted off the event loop: two first requests at once must not each build a lease book (the one
    # that loses would drop the leases it granted, and both write the same state file).
    leases_lock = threading.Lock()
    # Serialize grant batches in the worker so HTTP cancellation cannot release the lock mid-batch.
    grant_lock = threading.Lock()
    lease_nonces: dict[str, float] = {}
    # The taken keys of the ledger version last leased from: rebuilt once per version, not per request.
    lease_seen: dict[str, Any] = {}

    from reliquary.validator.lease_observations import observe
    observation_path = os.environ.get("RELIQUARY_OWNER_LEASE_DB")

    async def observe_grants(hotkey, granted):
        if observation_path and granted:
            await observe(observation_path, "grants", job_id, hotkey, granted)

    def _leases(job: JobSpec):
        from reliquary.corpus.draw_leases import DrawLeases

        leases = leases_by_job.get(job.job_id)
        if leases is not None:
            return leases
        with leases_lock:
            leases = leases_by_job.get(job.job_id)
            if leases is not None:
                return leases
            if auction is None:
                leases = DrawLeases(job, validator_fault=lease_fault, held=lease_held)
            elif _is_base(auction):
                # A base lease costs nothing to drop; beside the order's state to survive a restart.
                leases = DrawLeases(job, free_drops=True, limit_per_hotkey=True, validator_fault=lease_fault,
                                    held=lease_held,
                                    state_path=(auction.state_path.with_suffix(".leases.json")
                                                if auction.state_path is not None else None))
                auction.bind_holdings(leases.counts)
            else:
                # Beside the auction's state, so a control restart keeps the leases in flight.
                book: list = []
                leases = DrawLeases(job, limit_per_hotkey=False, validator_fault=lease_fault, held=lease_held,
                                    on_unused=lambda lease, held: auction.lease_ended(lease.hotkey, lease.price, held),
                                    state_path=(auction.state_path.with_suffix(".leases.json")
                                                if auction.state_path is not None else None),
                                    on_lapse=((lambda lease: _twin_lapsed(book[0], lease))
                                              if _priced_by_contract(auction) and job.episode is None else None))
                book.append(leases)
                auction.bind_holdings(leases.counts)
            leases_by_job[job.job_id] = leases
            return leases

    def _twin_lapsed(leases, lease) -> None:
        """A contract order's tail (spec section 12): a lapsed slot is kept for the two fastest reliable contracted
        miners at once, each handed its twin lease in its next answer; without two, it is leased again as any open
        slot. Under the leases' lock."""
        if lease.twin or leases.holders_now(lease.prompt_index, lease.slot) or not auction.in_tail():
            return
        pair = auction.tail_pair(exclude=(lease.hotkey,))
        if pair is None:
            return
        queued = {}
        for hotkey in pair:
            terms = auction.twin_terms(hotkey)
            if terms is not None:
                queued[hotkey] = {"price": terms.price, "offer": terms.offer, "q": terms.q,
                                  "seconds": auction.lease_seconds(hotkey, leases.seconds)}
        if len(queued) == 2:
            leases.queue_twins(lease.prompt_index, lease.slot, queued)

    def announce(sid: str) -> None:
        if sid not in announced and on_accepted is not None:
            on_accepted(sid)
            announced.add(sid)

    async def recover_records(job: JobSpec | None = None) -> None:
        if job is None:
            job = await _read_job_checked()
        if job is None:
            return
        async with record_lock:
            snapshot, _ = await _from_store(store.read_ledgers(job_id), "ledger recovery read")
            state = _rebuild_ledgers_checked(job, snapshot)
            record_arrivals.update((ref["submission_id"], ref["received_at"]) for ref in state.records)
            try:
                await _from_store(recover_pending_records(store, records, job, on_recovered=announce),
                                  "accepted record recovery")
            except (ValueError, LedgerSnapshotError) as exc:
                raise _ledger_corrupt(exc) from exc
            except CorpusStoreConflict as exc:
                raise HTTPException(status_code=503, detail="corpus_records_pending") from exc
            current, _ = await _from_store(store.read_ledgers(job_id), "ledger recovery readback")
            current_refs = _rebuild_ledgers_checked(job, current).records
            record_arrivals.update((ref["submission_id"], ref["received_at"]) for ref in current_refs)
            pending = {ref["submission_id"] for ref in current_refs}
            for sid in list(record_arrivals):
                if sid not in pending and not active_records[sid]:
                    del record_arrivals[sid]
                    active_records.pop(sid, None)
                    announced.discard(sid)
    # The sealed part of the seen set, touched only under `ledger_lock`; the
    # startup path hands in one it has already loaded.
    if seen_index is None:
        seen_index = SeenIndex(store, job_id)
    # One rebuilt ledger state, keyed by the ETag it was read under (`_read_state`).
    read_cache: dict[str, Any] = {}
    # A read started before a confirmed local ledger write cannot replace its contract progress.
    progress_version = 0
    # The last open map (`corpus_open`): when it was built, from which state.
    open_cache: dict[str, Any] = {}
    open_lock = asyncio.Lock()

    async def _from_store(call, what: str):
        try:
            return await call
        except _STORE_TRANSPORT_ERRORS as exc:
            logger.warning("corpus store %s for job %s failed: %r", what, job_id, exc)
            raise HTTPException(status_code=503, detail="corpus_store_unavailable") from exc
    # Also exposed, so the mount can reach the check without the handler.
    router.prompt_fidelity = prompt_fidelity

    def _accepted_record(request: CorpusSubmissionRequest, served: str,
                         episode_facts: IntakeFacts | None = None, *, received_at=None,
                         pricing: Mapping | None = None, prompt_tokens: int | None = None) -> dict:
        # Staging is not auditable. Only a ledger-committed reference may
        # publish this body under the canonical submissions prefix.
        from reliquary.protocol.signatures import corpus_submission_id

        submission_id = corpus_submission_id(request)
        if episode_facts is not None:
            trajectory = request.trajectory.model_dump()
            transcript = trajectory.get("transcript")
            if transcript is None:
                trajectory.pop("transcript", None)      # replay records stay as they were
            elif isinstance(transcript.get("token"), dict):
                # The token's signature is a bearer secret, never written to R2; the
                # grader and the export read its claims only.
                transcript["token"].pop("signature", None)
            # The prompt the audit prefills is the validator's own render,
            # never the miner's.
            trajectory["prompt_tokens"] = list(episode_facts.prompt_ids)
            schema, token_count, completions = RECORD_SCHEMA_V2, episode_facts.token_count, [trajectory]
        else:
            schema = RECORD_SCHEMA
            token_count = sum(len(c.tokens) for c in request.completions)
            completions = [c.model_dump() for c in request.completions]
        record = {
            "schema": schema,
            "submission_id": submission_id,
            "job_id": served,
            "hotkey": request.miner_hotkey,
            "cursor": request.cursor,
            "prompt_index": request.prompt_index,
            "rendered_prompt": request.rendered_prompt,
            "received_at": time.time() if received_at is None else received_at,
            "token_count": token_count,
            **({key: pricing[key] for key in LEASE_RECORD_KEYS} if pricing else {}),
            **({LEASE_Q_KEY: float(pricing[LEASE_Q_KEY])}
               if pricing and pricing.get(LEASE_Q_KEY) is not None else {}),
            **({TAIL_TWIN_KEY: True} if pricing and pricing.get(TAIL_TWIN_KEY) else {}),
            # Single-turn only: what an input-priced ceiling pays the prompt for.
            **({"prompt_token_count": int(prompt_tokens)}
               if prompt_tokens is not None and episode_facts is None else {}),
            "completions": completions,
        }
        return record

    async def _record_accepted(request: CorpusSubmissionRequest, served: str,
                               episode_facts: IntakeFacts | None = None, pricing: Mapping | None = None,
                               prompt_tokens: int | None = None) -> bool | None:
        """True: written (or no record store); False: already recorded; None: not written."""
        if records is None:
            return True
        record = _accepted_record(request, served, episode_facts, pricing=pricing,
                                  prompt_tokens=prompt_tokens)
        submission_id = record["submission_id"]
        written = False
        for attempt in range(RECORD_WRITE_ATTEMPTS):
            try:
                written = await records.write_submission(served, submission_id, record)
                break
            except Exception:
                logger.warning(
                    "corpus record %s write attempt %d failed",
                    submission_id[:12],
                    attempt + 1,
                )
        else:
            # The slot is consumed and the tokens go unpaid: the one loss this
            # design accepts rather than paying for a record it cannot keep.
            logger.critical(
                "corpus record %s could not be written; its tokens go unpaid",
                submission_id[:12],
            )
            return None
        if not written:
            # Create-only store: False means this id already exists, almost
            # always a resend of the same signed submission whose record is
            # already queued -- not a fault, and not a second announcement.
            logger.info("corpus record %s already recorded", submission_id[:12])
            return False
        if on_accepted is not None:
            # The slot and the record are both already durable: a subscriber's
            # own bug must not turn that into a bare 500, which would send the
            # miner a retry that is then refused as a duplicate submission.
            try:
                on_accepted(submission_id)
            except Exception:
                logger.exception(
                    "corpus on_accepted callback failed for %s", submission_id[:12]
                )
        return True

    async def seal(chunks: list[list[str]]) -> list[SegmentRef]:
        """Seal pending digests into segments; shared by submit and skip."""
        # Written before any ledger names them (I2); a lost ledger write
        # leaves them orphaned and uncounted (I4); resealing the same
        # pending set later lands on the same names.
        gate = asyncio.Semaphore(SEGMENT_PARALLELISM)

        async def one(chunk: list[str]) -> SegmentRef:
            async with gate:
                try:
                    segment_id = await _from_store(
                        store.write_seen_segment(job_id, chunk), "seen segment write"
                    )
                except CorpusStoreConflict as exc:
                    # A create that stayed contended with the key still
                    # absent: nothing is named yet, so the miner retries.
                    logger.warning("corpus seen segment for %s: %s", job_id, exc)
                    raise HTTPException(
                        status_code=503, detail="corpus_store_unavailable"
                    ) from exc
                except CorpusSegmentCorrupt as exc:
                    raise _ledger_corrupt(LedgerSnapshotError(str(exc))) from exc
            seen_index.remember(segment_id, chunk)
            return SegmentRef(segment_id, len(chunk))

        return await _all_or_cancel(one(chunk) for chunk in chunks)

    @router.get(JOB_PATH)
    async def corpus_job() -> dict:
        job = await _read_job_checked()
        if job is None:
            raise HTTPException(status_code=404, detail="corpus_job_unknown")
        return job.to_contract()

    @router.get(CURSOR_PATH)
    async def corpus_cursor(hotkey: str) -> dict:
        job = await _read_job_checked()
        if job is None:
            raise HTTPException(status_code=404, detail="corpus_job_unknown")
        state = await _read_state(job)
        return {"hotkey": hotkey, "cursor": state.cursors.expected(hotkey)}

    @router.post(SUBMIT_PATH, response_model=CorpusSubmissionResponse)
    async def submit_corpus(
        request: CorpusSubmissionRequest,
    ) -> CorpusSubmissionResponse:
        # The intake's clock, read on arrival (a signed job's deadline is when the
        # submission was received, not when its check ran).
        arrival_ms = int(time.time() * 1000) if observation_path else None
        intake_clock = getattr(episode_intake, "clock", None)
        received = intake_clock() if intake_clock is not None else None
        # First, and before the store is touched at all: another job's work is
        # not this validator's to admit, record or eventually pay for.
        if request.job_id != job_id:
            return _refuse(
                CorpusRejectReason.JOB_NOT_SERVED,
                {"job_id": request.job_id, "serves": [job_id]},
            )

        # Before anything reads or writes: an unsigned submission must not
        # reach the ledgers, or a spoofed hotkey consumes another miner's work.
        try:
            verified = verify_signature(request)
        except CorpusSignatureUnavailable:
            return _refuse(CorpusRejectReason.SIGNATURE_UNVERIFIABLE)
        if not verified:
            return _refuse(CorpusRejectReason.BAD_SIGNATURE)

        gated = await _hotkey_refusal(request.miner_hotkey)
        if gated is not None:
            return _refuse(gated)

        # `JobError` subclasses `ValueError`, so `_read_job_checked` catches it
        # first: a manifest in the bucket that no longer parses is an operator
        # fault, and left uncaught here it would disguise itself as an unknown
        # job instead of naming the corrupt one.
        started = time.perf_counter()
        job = await _read_job_checked()
        if job is None:
            return _refuse(
                CorpusRejectReason.JOB_UNKNOWN, {"job_id": job_id}
            )
        if observation_path and has_draw(job):
            book = _leases(job)
            lease = book.observed_lease(request.miner_hotkey, request.prompt_index, request.cursor)
            if lease is not None:
                from reliquary.protocol.signatures import corpus_submission_id
                await observe(observation_path, "signed_receipt", job_id, request.miner_hotkey,
                              lease.lease_id, arrival_ms, lambda: corpus_submission_id(request))

        timing = {"job_read": time.perf_counter() - started}

        # The fidelity check indexes the prompt source, so a miner-controlled
        # index is bounded before it can raise on the operator's behalf. On a
        # `free` job this is the bound `admit` applies, reached earlier; on
        # `miner_walk` `admit` compares against `job_walk_index` instead, which
        # is a stricter rule inside this one.
        # The index is a SOURCE index: a job starting at S owns [S, S+N).
        if not job.owns(request.prompt_index):
            return _refuse(
                CorpusRejectReason.PROMPT_MISMATCH,
                out_of_range_detail(job, request.prompt_index),
            )
        episode_facts: IntakeFacts | None = None
        prompt_tokens: int | None = None
        if job.episode is None and request.trajectory is not None:
            return _refuse(CorpusRejectReason.MALFORMED_SUBMISSION,
                           {"trajectory": "this job takes completions, not a trajectory"})
        if job.episode is not None:
            if episode_intake is None:
                logger.error("corpus job %s is an episode job but has no episode intake", job_id)
                raise HTTPException(status_code=500, detail="corpus_episode_intake_unconfigured")
            # Every refusal here precedes any slot or cursor consumption. The
            # signed intake's deadline is the time the submission arrived.
            check = (functools.partial(episode_intake.check, request, received=received)
                     if received is not None else functools.partial(episode_intake.check, request))
            try:
                # On the intake's own threads when it has them (a suite one,
                # which waits on its replay pool), else the default executor.
                outcome = await asyncio.get_running_loop().run_in_executor(
                    getattr(episode_intake, "executor", None), check)
            except ReplayUnavailable as exc:
                # Ours, not the miner's: a retryable 503, never a refusal.
                logger.error("corpus job %s: replay unavailable: %s", job_id, exc)
                raise HTTPException(status_code=503, detail="corpus_replay_unavailable") from exc
            if not isinstance(outcome, IntakeFacts):
                if getattr(outcome, "retry_after", None) is not None:
                    raise _retry_later(outcome)
                try:
                    reason = CorpusRejectReason(outcome.reason)
                except ValueError:
                    # A validator bug, not the miner's fault.
                    logger.error("episode intake refused with unknown reason %r", outcome.reason)
                    raise HTTPException(status_code=500, detail="corpus_episode_intake_reason") from None
                return _refuse(reason, outcome.detail)
            episode_facts = outcome
            token_counts = [outcome.token_count]
            last_token_ids = [outcome.last_token_id]
            digests = [outcome.digest]
        else:
            try:
                fidelity = await prompt_fidelity(
                    request.rendered_prompt, job=job, prompt_index=request.prompt_index
                )
            except CorpusPromptSourceError as exc:
                # The manifest names a source this binary cannot serve, so every
                # submission to this job fails identically. `jobs create` refuses
                # such a source, so reaching here means this validator does not
                # have the environments the declaring operator had.
                logger.error(
                    "corpus job %s has an unusable prompt source: %s", job_id, exc
                )
                raise HTTPException(
                    status_code=500, detail="corpus_prompt_source_unusable"
                ) from exc
            if not fidelity.ok:
                return _refuse(CorpusRejectReason(fidelity.reason), fidelity.detail)

            # Derived here, from the tokens alone. See this module's docstring.
            arrays = [completion.tokens for completion in request.completions]
            token_counts = [len(tokens) for tokens in arrays]
            last_token_ids = [tokens[-1] for tokens in arrays]
            digests = [
                completion_digest(request.prompt_index, tokens) for tokens in arrays
            ]

            if vocab_size is not None:
                # Before the text check, which cannot see these (decode drops
                # unknown ids), and before any write: the auditor's prefill would
                # otherwise be the first thing to trip on them.
                for index, tokens in enumerate(arrays):
                    if max(tokens) >= vocab_size:
                        return _refuse(
                            CorpusRejectReason.TOKEN_OUT_OF_VOCAB,
                            {"completion": index, "vocab_size": vocab_size},
                        )

            for completion in request.completions:
                text = check_text_matches_tokens(
                    completion.tokens,
                    completion.text,
                    tokenizer=tokenizer,
                    eos_token_id=job.eos_token_id,
                )
                if not text.ok:
                    return _refuse(CorpusRejectReason(text.reason), text.detail)
            prompt_tokens = await count_prompt_tokens(tokenizer, request.rendered_prompt)

        # A signed-sandbox session's seen key joins the turn's digests: recorded in the
        # same compare-and-swap that consumes the slot (admit refuses it when seen).
        session_key = getattr(episode_facts, "session_key", "") or None
        seen_keys = [*digests, session_key] if session_key else list(digests)
        drawn = has_draw(job)
        if drawn:
            # A forced-draw eval job: the draw slot is taken at its current attempt in the same compare-and-swap,
            # and its digests are salted with that attempt so an honest redo of a failed slot is no duplicate.
            seen_keys = draw_seen_keys(request.prompt_index, request.cursor, digests,
                                       [session_key] if session_key else ())
            # Another hotkey's live lease on this slot: it is decoding it (``corpus.draw_leases``).
            if _leases(job).refusal(request.miner_hotkey, request.prompt_index, request.cursor) is not None:
                return _refuse(CorpusRejectReason.DRAW_SLOT_LEASED,
                               {"prompt_index": request.prompt_index, "cursor": request.cursor})
        twins = drawn and job.episode is None and _priced_by_contract(auction)
        if twins:
            twin = _leases(job).twin_open(request.miner_hotkey, request.prompt_index, request.cursor)
            if twin is not None:
                return await _submit_twin(job, request, twin, token_counts, last_token_ids, digests, prompt_tokens)
        # A job priced by auction pays a slot at its lease's price, less the hotkey's debt (``corpus.token_auction``):
        # the debit is taken now and given back unless this submission is newly accepted.
        pricing: dict | None = None
        own = None
        if auction is not None and drawn:
            own = _leases(job).held(request.miner_hotkey, request.prompt_index, request.cursor)
            if own is not None and own.price is not None:
                value = float(own.price) * sum(token_counts)
                pricing = {"lease_price": float(own.price),
                           "lease_debit": auction.take_debit(request.miner_hotkey, value),
                           "granted_at": own.granted_at, "offer": own.offer}
                if own.q is not None:
                    pricing[LEASE_Q_KEY] = float(own.q)

        def unpriced() -> None:
            nonlocal pricing
            if pricing is not None and pricing["lease_debit"] > 0:
                auction.refund_debit(request.miner_hotkey, pricing["lease_debit"])
            pricing = None if pricing is None else {**pricing, "lease_debit": 0.0}

        lease_required = auction is not None and drawn and pricing is None
        if lease_required and not durable_records:
            return _refuse(CorpusRejectReason.LEASE_REQUIRED,
                           {"prompt_index": request.prompt_index, "cursor": request.cursor})
        timing["checks"] = time.perf_counter() - started - timing["job_read"]

        record = None
        if durable_records:
            from reliquary.protocol.signatures import corpus_submission_id

            await recover_records(job)
            sid = corpus_submission_id(request)
            standing = await _from_store(records.read_submission(job_id, sid), "accepted record read")
            # Freeze arrival only after the read. No await may let the feed's
            # coverage advance between this timestamp and its pending fence.
            record = _accepted_record(request, job_id, episode_facts, pricing=pricing,
                                      prompt_tokens=prompt_tokens)
            if standing is not None:
                # A response can be lost after publication. The identical signed
                # request retrieves its acceptance without consuming another slot.
                unpriced()
                arrival = standing.get("received_at")
                if (type(arrival) not in (int, float) or not math.isfinite(arrival) or arrival < 0
                        or not _same_record(standing, record, arrival)):
                    raise _ledger_corrupt(LedgerSnapshotError("existing accepted record differs"))
                state = await _read_state(job)
                return _respond(Verdict(True, "accepted", slots_remaining=state.slots.remaining(request.prompt_index)))
            if lease_required:
                return _refuse(CorpusRejectReason.LEASE_REQUIRED,
                               {"prompt_index": request.prompt_index, "cursor": request.cursor})
            active_records[sid] += 1
            # Fence coverage before queueing. The serialized turn stages only
            # entries its native admission plan actually accepts.
            record_arrivals.setdefault(sid, record["received_at"])
            record["received_at"] = record_arrivals[sid]

        def decide(slots: SlotLedger, cursors: CursorLedger, seen: AbstractSet[str]) -> Verdict:
            # Run inside a ledger turn, against the ledgers as the entries
            # before this one in the turn left them (`plan_turn`).
            verdict = admit(
                job,
                hotkey=request.miner_hotkey,
                cursor=request.cursor,
                prompt_index=request.prompt_index,
                checkpoint_sha256=request.checkpoint_sha256,
                token_counts=token_counts,
                last_token_ids=last_token_ids,
                digests=(attempt_digests(request.prompt_index, request.cursor,
                                         slots.slot_attempt(request.prompt_index, request.cursor), digests)
                         if drawn else digests),
                slots=slots,
                cursors=cursors,
                seen=seen,
                proof_counts=(None if episode_facts is not None
                              else [len(c.proofs) for c in request.completions]),
                proof_chunk_tokens=None if episode_facts is not None else proof_chunk_tokens,
                episode_checked=episode_facts is not None,
                session_key=session_key,
            )
            if verdict.accepted and own is not None and own.twin:
                # Known before any handler of this turn resumes: who took a twin slot is never paid as its twin.
                twin_takers[(request.prompt_index, request.cursor)] = request.miner_hotkey
            return verdict

        # A signed-sandbox session is claimed before the write and the claim ends
        # exactly once: `accepted` after an accepting write, `release` otherwise.
        claim_open = [False]

        async def end_claim(accepted: bool) -> None:
            if not claim_open[0]:
                return
            claim_open[0] = False
            try:
                if accepted:
                    await episode_intake.accepted(episode_facts)
                else:
                    await episode_intake.release(episode_facts)
            except Exception:
                logger.exception("ending sandbox session %s's claim failed",
                                 getattr(episode_facts, "session_id", "?"))

        async def abandoned() -> None:
            await end_claim(False)

        async def settled(turn: _TurnResult) -> None:
            # Outside the turn: the record is create-only and keyed by its own
            # id, so it needs no turn on the ledger. Run even if the miner hung
            # up, so a slot the ledger consumed always gets its record.
            accepted = turn.verdict is not None and turn.verdict.accepted
            try:
                if not accepted:
                    return
                timing.update(turn.timing)
                mark = time.perf_counter()
                if record is not None:
                    await recover_records(job)
                else:
                    await _record_accepted(request, job_id, episode_facts, pricing, prompt_tokens)
                timing["record_write"] = time.perf_counter() - mark
            finally:
                # Whatever the record step does: the ledger's verdict decides.
                await end_claim(accepted)
            timing["total"] = time.perf_counter() - started
            logger.info(
                "corpus submission timing %s: %s attempts=%d batch=%d",
                request.miner_hotkey[:12],
                " ".join(f"{k}={v:.3f}" for k, v in timing.items()),
                turn.attempts,
                turn.batch,
            )

        if session_key is not None:
            refused = await episode_intake.claim(episode_facts)
            if refused is not None:
                if refused.retry_after is not None:
                    raise _retry_later(refused)
                return _refuse(CorpusRejectReason(refused.reason), refused.detail)
            claim_open[0] = True

        try:
            turn = await _take_turn(job, decide, seen_keys, settled,
                                    abandoned if session_key is not None else None,
                                    record=record)
        except asyncio.TimeoutError:
            unpriced()
            logger.warning(
                "corpus ledger turn for %s not granted within %.0f s (miner %s)",
                job_id, ledger_lock_timeout, request.miner_hotkey[:12],
            )
            # Nothing was consumed, so the same work resubmits cleanly.
            raise HTTPException(status_code=503, detail="corpus_ledger_contention") from None
        except BaseException:
            unpriced()
            raise
        written = turn.verdict
        if pricing is not None:
            if written is not None and written.accepted:
                auction.observe_tokens(sum(token_counts))
                await _off_loop(auction, auction.observe_delivery, request.miner_hotkey,
                                time.time() - pricing["granted_at"], offer=pricing["offer"],
                                tokens=sum(token_counts))
            else:
                unpriced()

        # A twin refused because the other twin took the slot (or with it the job's last) in the same turn did not
        # take it itself: it is still paid as a twin.
        own_twin = (twins and written is not None and own is not None and own.twin and not written.accepted
                    and written.reason in (CorpusRejectReason.DRAW_SLOT_TAKEN.value, "job_complete")
                    and twin_takers.get((request.prompt_index, request.cursor)) not in (None, request.miner_hotkey))
        if own_twin or (written is not None and drawn
                        and (written.accepted or written.reason == CorpusRejectReason.DRAW_SLOT_TAKEN.value)):
            # The slot is taken: its leases end.
            _leases(job).settle(request.prompt_index, request.cursor, None if own_twin else request.miner_hotkey)
            if own_twin:
                twin = _leases(job).twin_open(request.miner_hotkey, request.prompt_index, request.cursor)
                if twin is not None:
                    return await _submit_twin(job, request, twin, token_counts, last_token_ids, digests,
                                              prompt_tokens)
        if written is not None:
            if record is not None and not written.accepted:
                # Concurrent retries of the same signed request can share a
                # ledger turn. Only the verified canonical receipt makes the
                # losing duplicate an idempotent acceptance.
                await recover_records(job)
                standing = await _from_store(records.read_submission(job_id, sid),
                                              "accepted record retry read")
                if standing is not None:
                    arrival = standing.get("received_at")
                    if (type(arrival) not in (int, float) or not math.isfinite(arrival) or arrival < 0
                            or not _same_record(standing, record, arrival)):
                        raise _ledger_corrupt(LedgerSnapshotError("existing accepted record differs"))
                    state = await _read_state(job)
                    written = Verdict(True, "accepted", slots_remaining=state.slots.remaining(request.prompt_index))
            response = _respond(written)
            if written.accepted and drawn and auction is not None:
                swapped = await _swap_leases(job, request.miner_hotkey)
                if twins:
                    taken = await asyncio.to_thread(_leases(job).take_twins, request.miner_hotkey)
                    swapped = [*taken, *swapped]
                if swapped:
                    await observe_grants(request.miner_hotkey, swapped)
                    response.detail["next_leases"] = [lease.to_wire() for lease in swapped]
            return response

        logger.warning(
            "corpus ledgers for %s stayed contended over %d attempts (miner %s)",
            job_id,
            max_write_attempts,
            request.miner_hotkey[:12],
        )
        # Nothing was consumed, so the same work resubmits cleanly.
        raise HTTPException(status_code=503, detail="corpus_ledger_contention")

    # Open twin leases with a submission in flight: one pay per twin lease, even for two different answers at once.
    twins_in_flight: set[str] = set()
    # Each twin slot's taker (prompt, slot) -> hotkey: its own resend sharing the turn is no twin's answer.
    twin_takers: dict[tuple[int, int], str] = {}

    async def _submit_twin(job, request, twin, token_counts, last_token_ids, digests,
                           prompt_tokens) -> CorpusSubmissionResponse:
        """The answer of a twin whose slot the other twin took (spec section 12): ``admit``'s checks, nothing
        consumed, paid at its own lease's price, recorded ``tail_twin``: never delivered nor billed."""
        if (twin.lease_id in twins_in_flight
                or twin_takers.get((request.prompt_index, request.cursor)) == request.miner_hotkey):
            return _refuse(CorpusRejectReason.DRAW_SLOT_TAKEN, {"draw_slot": request.cursor})
        twins_in_flight.add(twin.lease_id)
        try:
            state = await _read_state(job)
            verdict = admit_twin(job, cursor=request.cursor, prompt_index=request.prompt_index,
                                 checkpoint_sha256=request.checkpoint_sha256, token_counts=token_counts,
                                 last_token_ids=last_token_ids, digests=digests, slots=state.slots,
                                 proof_counts=[len(c.proofs) for c in request.completions],
                                 proof_chunk_tokens=proof_chunk_tokens)
            if not verdict.accepted:
                return _respond(verdict)
            hotkey, tokens = request.miner_hotkey, sum(token_counts)
            debit = auction.take_debit(hotkey, float(twin.price) * tokens)
            pricing = {"lease_price": float(twin.price), "lease_debit": debit, TAIL_TWIN_KEY: True}
            if twin.q is not None:
                pricing[LEASE_Q_KEY] = float(twin.q)
            written = await _record_accepted(request, job_id, None, pricing, prompt_tokens)
            if written is not True:
                auction.refund_debit(hotkey, debit)
                if written is None:
                    raise HTTPException(status_code=503, detail="corpus_store_unavailable")
                return _respond(verdict)          # a resend of the answer already recorded
            # Not a delivery of the order: its pace, mean record and the holder's rate stay as they were.
            _leases(job).end_twin(twin.lease_id)
            return _respond(verdict)
        finally:
            twins_in_flight.discard(twin.lease_id)

    async def _hotkey_refusal(hotkey: str) -> CorpusRejectReason | None:
        """The registration and ban gates, shared by submit and skip; called
        only once a signature has verified."""
        # An unregistered hotkey is never paid; refuse it before it costs a
        # store read or an audit. Unknown registrations are retried, not refused.
        if registration is not None:
            from reliquary.validator.corpus_registration import NOT_REGISTERED

            reason = await registration(hotkey)
            if reason == NOT_REGISTERED:
                return CorpusRejectReason.HOTKEY_NOT_REGISTERED
            if reason is not None:
                raise HTTPException(status_code=503, detail="corpus_registration_unavailable")

        # Right after the signature check and before anything is read or
        # written: an unsigned request must not be able to probe ban status.
        if is_banned is not None:
            try:
                banned = await is_banned(hotkey)
            except Exception as exc:
                # Same response `_from_store` gives a bucket transport error:
                # the miners document is unreachable, not that this hotkey
                # was cleared to submit.
                logger.warning("corpus ban check for %s failed: %r", hotkey[:12], exc)
                raise HTTPException(
                    status_code=503, detail="corpus_store_unavailable"
                ) from exc
            if banned:
                return CorpusRejectReason.MINER_BANNED
        return None

    @router.get(NEXT_PATH)
    async def corpus_next(hotkey: str) -> dict:
        """Where this hotkey's walk stands, how many slots that prompt has
        left, and ``skip_to``: the first later cursor whose prompt has a free
        slot (at most ``MAX_SKIP_STEPS`` on), so a miner crosses a run of full
        prompts in one skip. A read, exposed like the cursor: no signature, no
        write."""
        job = await _read_job_checked()
        if job is None:
            raise HTTPException(status_code=404, detail="corpus_job_unknown")
        if job.prompt_order != PROMPT_ORDER_MINER_WALK:
            # A free job has no walk: the miner chooses its prompts itself.
            raise HTTPException(status_code=409, detail="corpus_job_not_miner_walk")
        state = await _read_state(job)
        cursor = state.cursors.expected(hotkey)
        prompt_index = job_walk_index(job, hotkey, cursor)
        return {
            "cursor": cursor,
            "prompt_index": prompt_index,
            "slots_remaining": state.slots.remaining(prompt_index),
            "skip_to": skip_target(job, hotkey, cursor, state.slots),
        }

    def _open_response(body: dict) -> JSONResponse:
        return JSONResponse(body, headers={
            "Cache-Control": f"public, max-age={int(OPEN_CACHE_SECONDS)}"})

    def _open_cached() -> dict | None:
        if "body" in open_cache and _open_clock() - open_cache["at"] < OPEN_CACHE_SECONDS:
            return open_cache["body"]
        return None

    @router.get(OPEN_PATH)
    async def corpus_open() -> JSONResponse:
        """Which of the job's prompts still have a slot, for any prompt order:
        ``open`` is base64 of one bit per SOURCE row from ``prompt_start``
        (``slots.OPEN_ENCODING``), ``as_of`` the unix time the ledger was read.
        A read, exposed like the cursor: no signature, no write. One answer
        serves every caller for ``OPEN_CACHE_SECONDS``, so polling miners cost
        neither a bucket read nor a second pass over the ledger."""
        body = _open_cached()
        if body is not None:
            return _open_response(body)
        async with open_lock:
            # Whoever held the lock may have just built it.
            body = _open_cached()
            if body is not None:
                return _open_response(body)
            job = await _read_job_checked()
            if job is None:
                raise HTTPException(status_code=404, detail="corpus_job_unknown")
            if job.prompt_count > OPEN_MAX_PROMPTS:
                raise HTTPException(status_code=409, detail="corpus_job_open_too_large")
            state = await _read_state(job)
            as_of = time.time()
            if open_cache.get("state") is state:
                # The same ledger version: the map stands, only its age moves.
                body = {**open_cache["body"], "as_of": as_of}
            else:
                # Off the loop: a pass over every consumed prompt.
                bitmap, opened = await asyncio.to_thread(state.slots.open_bitmap)
                body = {
                    "job_id": job.job_id,
                    "prompt_start": job.prompt_start,
                    "prompt_count": job.prompt_count,
                    "open_count": opened,
                    "as_of": as_of,
                    "encoding": OPEN_ENCODING,
                    "open": base64.b64encode(bitmap).decode("ascii"),
                }
                if has_draw(job):
                    body["draw_slots"] = await asyncio.to_thread(_taken_draw_slots, job, state)
            open_cache.update(at=_open_clock(), state=state, body=body)
            return _open_response(body)

    @router.post(SKIP_PATH, response_model=CorpusSkipResponse)
    async def skip_corpus(request: CorpusSkipRequest) -> CorpusSkipResponse:
        """Step this hotkey's cursor from ``cursor`` to ``to_cursor`` over walk
        positions that are ALL full, exactly as that many ``prompt_full``
        refusals would (``admission.skip``), in one ledger write under the same
        turn and compare-and-swap as submit. Nothing is paid or recorded and
        no digest is seen."""
        if request.job_id != job_id:
            return _refuse_skip(
                CorpusRejectReason.JOB_NOT_SERVED,
                {"job_id": request.job_id, "serves": [job_id]},
            )
        if verify_skip_signature is None:
            return _refuse_skip(CorpusRejectReason.SIGNATURE_UNVERIFIABLE)
        try:
            verified = verify_skip_signature(request)
        except CorpusSignatureUnavailable:
            return _refuse_skip(CorpusRejectReason.SIGNATURE_UNVERIFIABLE)
        if not verified:
            return _refuse_skip(CorpusRejectReason.BAD_SIGNATURE)
        gated = await _hotkey_refusal(request.miner_hotkey)
        if gated is not None:
            return _refuse_skip(gated)
        job = await _read_job_checked()
        if job is None:
            return _refuse_skip(CorpusRejectReason.JOB_UNKNOWN, {"job_id": job_id})

        # Decided first against the shared read state: a refusal writes
        # nothing, so it need not queue behind submissions for the ledger. An
        # accept is only a candidate; it is decided again under the lock.
        cached = await _read_state(job)
        refused = skip_refusal(
            job,
            hotkey=request.miner_hotkey,
            cursor=request.cursor,
            prompt_index=request.prompt_index,
            to_cursor=request.to_cursor,
            slots=cached.slots,
            cursors=cached.cursors,
        )
        if refused is not None:
            return _skip_refused(refused)

        landed: list[int] = []

        def decide(slots: SlotLedger, cursors: CursorLedger, seen: AbstractSet[str]) -> Verdict:
            # Decided again inside the turn, against the ledgers as the entries
            # before it left them; a refusal moves nothing and costs no write.
            verdict = skip(
                job,
                hotkey=request.miner_hotkey,
                cursor=request.cursor,
                prompt_index=request.prompt_index,
                to_cursor=request.to_cursor,
                slots=slots,
                cursors=cursors,
            )
            # Where THIS skip left the cursor, before a later entry moves it.
            landed[:] = [cursors.expected(request.miner_hotkey)]
            return verdict

        try:
            turn = await _take_turn(job, decide, ())
        except asyncio.TimeoutError:
            raise HTTPException(status_code=503, detail="corpus_ledger_contention") from None
        verdict = turn.verdict
        if verdict is None:
            raise HTTPException(status_code=503, detail="corpus_ledger_contention")
        if not verdict.accepted:
            return _skip_refused(verdict)
        moved = landed[0]
        logger.debug(
            "corpus skip %s: cursor %d -> %d over full prompts",
            request.miner_hotkey[:12], request.cursor, moved,
        )
        return CorpusSkipResponse(
            reason=CorpusRejectReason.ACCEPTED,
            skipped=True,
            cursor=moved,
            slots_remaining=0,
        )

    async def _take_turn(job: JobSpec, decide, digests: Sequence[str],
                         settled=None, abandoned=None, *, record=None) -> "_TurnResult":
        """Queue one decision for the next ledger turn and wait for its
        verdict. Raises ``asyncio.TimeoutError`` when no turn takes it within
        ``ledger_lock_timeout`` (it is then withdrawn: nothing was consumed);
        once a turn has taken it, it waits for that turn as a lock holder did."""
        loop = asyncio.get_running_loop()
        entry = _TurnEntry(job, decide, digests, loop.create_future(), time.perf_counter(),
                           settled, abandoned, record=record)
        turn_queue.append(entry)
        _wake_committer()
        try:
            done, _ = await asyncio.wait({entry.future}, timeout=ledger_lock_timeout)
        except BaseException:
            if not entry.taken:
                turn_queue.remove(entry)
                _abandon(entry)
                await release_record(entry)
            raise
        if not done and not entry.taken:
            turn_queue.remove(entry)
            _abandon(entry)
            await release_record(entry)
            raise asyncio.TimeoutError
        # Shielded: a request cancelled now must not cancel its turn's result
        # out from under the batch it shares, nor its record write.
        return await asyncio.shield(entry.finisher)

    def _abandon(entry: _TurnEntry) -> None:
        """An entry withdrawn before any turn took it: its `abandoned` runs in a task
        of its own, since the handler withdrawing it may be cancelled."""
        if entry.abandoned is not None:
            task = asyncio.get_running_loop().create_task(entry.abandoned())
            finishing.add(task)
            task.add_done_callback(_finished)

    async def _finish(entry: _TurnEntry) -> _TurnResult:
        try:
            turn = await entry.future
        except BaseException:
            if entry.abandoned is not None:
                await entry.abandoned()
            raise
        else:
            if entry.settled is not None:
                await entry.settled(turn)
            return turn
        finally:
            # The detached turn, not its HTTP handler, owns this fence.
            await release_record(entry)

    async def release_record(entry: _TurnEntry) -> None:
        if entry.record is None:
            return
        sid = entry.record["submission_id"]
        active_records[sid] -= 1
        if not active_records[sid]:
            active_records.pop(sid, None)
        try:
            current, _ = await store.read_ledgers(job_id)
            committed = {ref["submission_id"] for ref in rebuild_ledgers(entry.job, current).records}
            if sid not in committed and not active_records[sid]:
                record_arrivals.pop(sid, None)
                announced.discard(sid)
        except Exception:
            logger.warning("corpus accepted record fence retained until recovery", exc_info=True)

    def _finished(task: asyncio.Task) -> None:
        finishing.discard(task)
        if not task.cancelled():
            # Retrieved, so one whose handler hung up is not logged as lost;
            # a handler still waiting raises it itself.
            task.exception()

    def _wake_committer() -> None:
        running = committer[0] if committer else None
        if (
            running is None
            or running.done()
            or running.get_loop() is not asyncio.get_running_loop()
        ):
            committer[:] = [asyncio.get_running_loop().create_task(_commit_turns())]

    async def _commit_turns() -> None:
        """Run ledger turns while anything waits for one. Each turn holds
        `ledger_lock` and takes up to ``ledger_batch_max`` waiting entries in
        arrival order, all read under one manifest."""
        loop = asyncio.get_running_loop()
        while turn_queue:
            async with ledger_lock:
                batch: list[_TurnEntry] = []
                while turn_queue and len(batch) < ledger_batch_max:
                    entry = turn_queue[0]
                    if entry.future.get_loop() is not loop or entry.future.done():
                        # Left behind by a loop that is gone; nobody awaits it.
                        turn_queue.popleft()
                        continue
                    if batch and entry.job is not batch[0].job and entry.job != batch[0].job:
                        # A changed manifest waits for its own turn.
                        break
                    turn_queue.popleft()
                    entry.taken = True
                    # Started at the take, before any await: from here the
                    # verdict and its record no longer depend on the handler.
                    entry.finisher = loop.create_task(_finish(entry))
                    finishing.add(entry.finisher)
                    entry.finisher.add_done_callback(_finished)
                    batch.append(entry)
                if batch:
                    await _run_turn(batch)

    async def _run_turn(batch: list[_TurnEntry]) -> None:
        """One read, every entry decided in order, at most one seal and one
        compare-and-swap; then each entry gets its own verdict. A conflict
        decides the whole batch again from a fresh read."""
        nonlocal progress_version
        began = time.perf_counter()
        job = batch[0].job
        live = list(batch)
        timing = dict.fromkeys(("ledger_read", "segments", "admit", "ledger_write"), 0.0)
        attempts = 0

        def settle(entry: _TurnEntry, verdict: Verdict | None) -> None:
            if not entry.future.done():
                entry.future.set_result(_TurnResult(
                    verdict, attempts, len(batch),
                    {**timing, "lock_wait": began - entry.enqueued},
                ))

        def fail(entry: _TurnEntry, exc: BaseException) -> None:
            if isinstance(exc, HTTPException):
                # One instance per waiter: each raises it in its own task.
                exc = HTTPException(exc.status_code, detail=exc.detail, headers=exc.headers)
            if not entry.future.done():
                entry.future.set_exception(exc)

        try:
            for attempts in range(1, max_write_attempts + 1):
                mark = time.perf_counter()
                snapshot, etag = await _from_store(store.read_ledgers(job_id), "ledger read")
                state = await asyncio.to_thread(_rebuild_ledgers_checked, job, snapshot)
                if state.schema == LEDGER_SCHEMA_V3 and not durable_records:
                    raise HTTPException(status_code=503, detail="corpus_durable_records_disabled")
                if state.records and any(entry.record is not None for entry in live):
                    # A queued burst can predate the first failed publication.
                    # Do not consume its next batch until the committed bodies
                    # are canonical; one batch is bounded by ledger_batch_max.
                    await recover_records(job)
                    snapshot, etag = await _from_store(store.read_ledgers(job_id), "ledger recovery read")
                    state = await asyncio.to_thread(_rebuild_ledgers_checked, job, snapshot)
                    if state.records:
                        raise HTTPException(status_code=503, detail="corpus_records_pending")
                timing["ledger_read"] += time.perf_counter() - mark

                # The integrity step before anything is decided (I2, I3).
                mark = time.perf_counter()
                await _ensure_seen(state.segments)
                timing["segments"] += time.perf_counter() - mark

                mark = time.perf_counter()
                try:
                    await asyncio.to_thread(seen_index.check_pending, state.pending)
                except LedgerSnapshotError as exc:
                    raise _ledger_corrupt(exc) from exc
                try:
                    plan = await asyncio.to_thread(
                        plan_turn, job, state, snapshot, live, seen_index,
                        seal_threshold=seal_threshold, segment_max=segment_max,
                    )
                except LedgerSnapshotError as exc:
                    raise _ledger_corrupt(exc) from exc
                timing["admit"] += time.perf_counter() - mark
                # An entry whose decision raised fails alone, with its own error.
                decided = []
                for entry, outcome in zip(live, plan.outcomes):
                    if isinstance(outcome, BaseException):
                        if isinstance(outcome, LedgerSnapshotError):
                            outcome = _ledger_corrupt(outcome)
                        fail(entry, outcome)
                    else:
                        decided.append((entry, outcome))
                live = [entry for entry, _ in decided]
                if plan.after is None:
                    # Refusals that moved nothing cost no write.
                    for entry, verdict in decided:
                        settle(entry, verdict)
                    return
                after = plan.after
                committed_refs = {ref["submission_id"]: ref for ref in after.get("pending_records", [])}
                for entry, verdict in decided:
                    if not verdict.accepted or entry.record is None:
                        continue
                    if entry.record_ref is None:
                        sid = entry.record["submission_id"]
                        try:
                            ref = await _from_store(records.stage_submission(job_id, sid, entry.record),
                                                    "accepted record staging")
                            _record_refs(job, [ref])
                            if ref["submission_id"] != sid or ref["received_at"] != entry.record["received_at"]:
                                raise LedgerSnapshotError("staged accepted record identity differs")
                        except CorpusStoreConflict as exc:
                            raise HTTPException(status_code=503, detail="corpus_records_pending") from exc
                        except (ValueError, LedgerSnapshotError) as exc:
                            raise _ledger_corrupt(exc) from exc
                        entry.record_ref = ref
                    ref = entry.record_ref
                    sid = ref["submission_id"]
                    if sid in committed_refs and committed_refs[sid] != ref:
                        raise _ledger_corrupt(LedgerSnapshotError("accepted record reference cannot be replaced"))
                    committed_refs[sid] = ref
                if committed_refs or "pending_records" in after:
                    after["schema"] = LEDGER_SCHEMA_V3
                    after["pending_records"] = sorted(committed_refs.values(), key=lambda ref: ref["submission_id"])
                mark = time.perf_counter()
                if plan.chunks:
                    sealed = await seal(plan.chunks)
                    after["seen_segments"] = [
                        *after["seen_segments"],
                        *({"id": ref.id, "count": ref.count} for ref in sealed),
                    ]
                timing["segments"] += time.perf_counter() - mark
                mark = time.perf_counter()
                try:
                    await _from_store(store.write_ledgers(job_id, after, etag), "ledger write")
                except CorpusStoreConflict:
                    continue
                finally:
                    timing["ledger_write"] += time.perf_counter() - mark
                if _priced_by_contract(auction):
                    progress_version += 1
                    auction.note_progress(plan.slots.filled, plan.slots.total)
                for entry, verdict in decided:
                    settle(entry, verdict)
                return
            # Contended past every attempt: each caller answers the retryable 503.
            for entry in live:
                settle(entry, None)
        except Exception as exc:
            # A failed acknowledgment may still have committed the CAS. Its
            # durable references, not this exception, decide recovery.
            for entry in live:
                fail(entry, exc)
        finally:
            for entry in batch:
                if not entry.future.done():
                    entry.future.cancel()

    async def _read_state(job: JobSpec) -> LedgerState:
        """The ledgers for READING: rebuilt once per ETag and shared by the
        cursor and next routes (and the skip's pre-check), so a miner polling
        does not parse the ledger again. Callers must not mutate it; every
        write path rebuilds its own copy under the lock."""
        version = progress_version
        snapshot, etag = await _from_store(store.read_ledgers(job_id), "ledger read")
        if etag is not None and read_cache.get("etag") == etag:
            state = read_cache["state"]
        else:
            state = await asyncio.to_thread(_rebuild_ledgers_checked, job, snapshot)
            if etag is not None:
                read_cache.update(etag=etag, state=state)
        if version == progress_version and _priced_by_contract(auction):
            auction.note_progress(state.slots.filled, state.slots.total)
        return state

    async def _read_job_checked() -> JobSpec | None:
        """The manifest, or the same named 500 ``submit_corpus`` raises on one
        that no longer parses -- shared so the GET routes, which read the
        identical object, fail the same way an operator's corrupt manifest.
        """
        try:
            job, _ = await _from_store(store.read_job(job_id), "manifest read")
        except JobError as exc:
            logger.error(
                "corpus job %s has an unreadable manifest: %s", job_id, exc
            )
            raise HTTPException(
                status_code=500, detail="corpus_job_manifest_corrupt"
            ) from exc
        except ValueError:
            # The id is not one the store could ever have written, so it names
            # no job; it must not become a 500 on a hostile request.
            return None
        return job

    def _ledger_corrupt(exc: LedgerSnapshotError) -> HTTPException:
        # A corrupt ledger or segment refuses every miner on this job until an
        # operator repairs it, so the refusal is named rather than a bare 500.
        logger.error("corpus ledgers for %s are unreadable: %s", job_id, exc)
        return HTTPException(status_code=500, detail="corpus_ledger_corrupt")

    def _taken_draw_slots(job: JobSpec, state: LedgerState) -> dict:
        """A forced-draw job's taken draw slots, by prompt with any: a hint so miners do not generate a taken
        sample. Read from the pending set and the segments already in memory, never loading one (``ensure`` is
        the submit path's), so a slot sealed in a segment not yet read here may be missing."""
        seen = set(state.pending)
        for ref in state.segments:
            seen.update(seen_index._contents.get(ref.id, ()))
        slots = slot_count(job)
        taken, cursors = {}, {}
        ledger = state.slots
        for prompt in range(job.prompt_start, job.prompt_end):
            open_cursors = ledger.draw_cursors(prompt, slots)
            if open_cursors > slots:
                cursors[str(prompt)] = open_cursors
            filled = [slot for slot in range(open_cursors)
                      if ledger.slot_exhausted(prompt, slot)
                      or slot_key(prompt, slot, ledger.slot_attempt(prompt, slot)) in seen]
            if filled:
                taken[str(prompt)] = filled
        hint = {"slots": slots, "taken": taken}
        if cursors:
            # Prompts with failures recorded before slots were (``SlotLedger.draw_cursors``).
            hint["cursors"] = cursors
        return hint

    async def _ensure_seen(refs: Sequence[SegmentRef]) -> None:
        """Load the segments a ledger version names: a missing or altered one
        is the named 500, a bucket that cannot answer the retryable 503."""
        try:
            await _from_store(seen_index.ensure(refs), "seen segment read")
        except LedgerSnapshotError as exc:
            raise _ledger_corrupt(exc) from exc

    def _rebuild_ledgers_checked(job: JobSpec, snapshot: Any) -> LedgerState:
        """``rebuild_ledgers``, translated the same way ``submit_corpus``
        translates it -- shared with the cursor route, which reads the same
        snapshot and must not turn a corrupt one into a bare lookup error.
        """
        try:
            return rebuild_ledgers(job, snapshot)
        except LedgerSnapshotError as exc:
            raise _ledger_corrupt(exc) from exc

    async def ledger_state(job: JobSpec | None = None) -> tuple[JobSpec | None, LedgerState | None]:
        """The manifest (read unless given) and the ledgers as the reads see
        them, for the status route."""
        if job is None:
            job = await _read_job_checked()
        if job is None:
            return None, None
        return job, await _read_state(job)

    router.ledger_state = ledger_state

    async def slots_remaining(prompt_index: int) -> int | None:
        """Slots this prompt still accepts, read fresh; None when the job is complete,
        unknown or does not own the prompt (the sandbox session issuer's view)."""
        job, state = await ledger_state()
        if job is None or state is None or state.slots.is_complete or not job.owns(prompt_index):
            return None
        return state.slots.remaining(prompt_index)

    def _lease_refused(reason, detail: dict | None = None) -> CorpusLeaseResponse:
        return CorpusLeaseResponse(leased=False, reason=str(getattr(reason, "value", reason)), detail=detail or {})

    async def _lease_gate(request) -> CorpusLeaseResponse | None:
        """The job, the signature and the hotkey gates of a lease or a release; None when they pass."""
        if request.job_id != job_id:
            return _lease_refused(CorpusRejectReason.JOB_NOT_SERVED, {"job_id": request.job_id, "serves": [job_id]})
        if verify_lease_signature is None:
            return _lease_refused(CorpusRejectReason.SIGNATURE_UNVERIFIABLE)
        try:
            verified = verify_lease_signature(request)
        except CorpusSignatureUnavailable:
            return _lease_refused(CorpusRejectReason.SIGNATURE_UNVERIFIABLE)
        if not verified:
            return _lease_refused(CorpusRejectReason.BAD_SIGNATURE)
        gated = await _hotkey_refusal(request.miner_hotkey)
        return _lease_refused(gated) if gated is not None else None

    def _grant_leases(job, state, hotkey: str, wanted: int):
        """Up to ``wanted`` leases for ``hotkey`` (off the event loop), and why the next one was not granted
        (None when all were)."""
        from reliquary.corpus.draw_leases import free_draw_slots

        with grant_lock:
            if lease_seen.get("state") is not state:
                built = set(state.pending)
                for ref in state.segments:
                    built.update(seen_index._contents.get(ref.id, ()))
                lease_seen.update(state=state, seen=built)
            seen = lease_seen["seen"]
            ledger = state.slots
            leases = _leases(job)

            def taken(prompt: int, slot: int) -> bool:
                return (leases.unservable(prompt, slot)
                        or slot_key(prompt, slot, ledger.slot_attempt(prompt, slot)) in seen)

            granted = []
            for _ in range(wanted):
                terms = None if auction is None else auction.admit(hotkey)
                if isinstance(terms, str):
                    return granted, terms
                try:
                    seconds = None if terms is None else auction.lease_seconds(
                        hotkey, leases.seconds, held=len(leases.held_by(hotkey)))
                    lease = leases.grant(hotkey, free_draw_slots(job, ledger, taken),
                                         price=None if terms is None else terms.price, seconds=seconds,
                                         offer=None if terms is None else terms.offer,
                                         q=None if terms is None else terms.q)
                finally:
                    if terms is not None:
                        auction.unreserve(terms)
                if lease is None or isinstance(lease, str):
                    return granted, "no_free_slot" if lease is None else lease
                granted.append(lease)
            return granted, None

    async def _swap_leases(job, hotkey: str):
        """An accepted submission of a hotkey whose offer swaps: its next leases, up to its slots, in the same
        answer (docs/design/2026-11-17-lease-allocation.md 3.5). Never fails the submission."""
        if auction is None or not auction.swaps(hotkey):
            return []
        try:
            if suspect_until is not None and await suspect_until(hotkey) is not None:
                return []                     # its audits just failed: no new work, as on the lease route
            state = await _read_state(job)
            if state.slots.is_complete:
                return []
            auction.note_progress(state.slots.filled, state.slots.total)
            granted, _ = await asyncio.to_thread(_grant_leases, job, state, hotkey, SWAP_LEASES)
        except Exception:
            logger.warning("corpus swap leases for %s failed", hotkey[:12], exc_info=True)
            return []
        return granted

    async def _dtype_refusal(request) -> dict | None:
        """The refusal detail of a bid or lease request in another dtype than the job's (absent: bfloat16), else
        None. Checked before anything is held or posted: never charged, never a contract."""
        from reliquary.corpus.job import DEFAULT_DTYPE

        spec = job if job is not None else await _read_job_checked()
        if spec is None:
            return None                       # the route's own job check names it
        wanted, given = job_dtype(spec), getattr(request, "dtype", None) or DEFAULT_DTYPE
        return None if given == wanted else {"job_dtype": wanted, "dtype": given}

    def _fresh(request) -> str | None:
        """Why a signed single-use request is stale or replayed, else None (its nonce is not taken yet)."""
        now = time.time()
        if abs(now - request.issued_at) > LEASE_REQUEST_SKEW_SECONDS:
            return "stale_request"
        for nonce in [n for n, until in lease_nonces.items() if until <= now]:
            del lease_nonces[nonce]
        return "replayed_request" if request.nonce in lease_nonces else None

    def _take_nonce(request) -> None:
        lease_nonces[request.nonce] = time.time() + 2 * LEASE_REQUEST_SKEW_SECONDS

    async def lease_corpus(request: CorpusLeaseRequest) -> CorpusLeaseResponse:
        """A light lease on one of this draw job's free slots (``corpus.draw_leases``)."""
        stale = _fresh(request)
        if stale is not None:
            return _lease_refused(stale, {"now": int(time.time())} if stale == "stale_request" else None)
        refused = await _lease_gate(request)
        if refused is not None:
            return refused
        mismatch = await _dtype_refusal(request)
        if mismatch is not None:
            return _lease_refused(CorpusRejectReason.DTYPE_MISMATCH, mismatch)
        if suspect_until is not None:
            # A hotkey whose audits just failed gets no new work until its suspicion ends: everything it sends
            # meanwhile is audited, most of it to be refused (2026-11-13: a caught hotkey's backlog held an
            # order's audit for 25 minutes). Its offer steps aside so its share goes to the offers behind it.
            try:
                until = await suspect_until(request.miner_hotkey)
            except Exception:
                logger.warning("corpus suspect check for %s failed", request.miner_hotkey[:12], exc_info=True)
                until = None
            if until is not None:
                if auction is not None:
                    auction.set_aside(request.miner_hotkey, until)
                return _lease_refused(CorpusRejectReason.MINER_SUSPECT, {"suspect_until": int(until)})
        _take_nonce(request)
        job = await _read_job_checked()
        if job is None:
            return _lease_refused(CorpusRejectReason.JOB_UNKNOWN, {"job_id": job_id})
        if not has_draw(job):
            return _lease_refused("not_a_draw_job")
        state = await _read_state(job)
        if state.slots.is_complete:
            if _is_base(auction):
                auction.note_progress(state.slots.filled, state.slots.total)   # its view says ended
            return _lease_refused(CorpusRejectReason.JOB_COMPLETE)
        wanted = 1 if request.count is None else int(request.count)
        if auction is not None and not _priced_by_contract(auction):
            auction.note_progress(state.slots.filled, state.slots.total)
        # A contract order's tail: the twin leases kept for this hotkey come first, on top of its allowance.
        twins = (await asyncio.to_thread(_leases(job).take_twins, request.miner_hotkey, wanted)
                 if _priced_by_contract(auction) and job.episode is None else [])
        granted, why = [], None
        if wanted > len(twins):
            granted, why = await asyncio.to_thread(_grant_leases, job, state, request.miner_hotkey,
                                                   wanted - len(twins))
        granted = [*twins, *granted]
        if not granted:
            return _lease_refused(why, None if auction is None
                                  else await _off_loop(auction, auction.view, request.miner_hotkey))
        detail = {}
        if auction is not None:
            detail = {"price_alpha_per_mtoken": auction.params.alpha_of(granted[0].price)}
        if why is not None:
            detail["stopped"] = why
        await observe_grants(request.miner_hotkey, granted)
        return CorpusLeaseResponse(leased=True, reason="accepted", **granted[0].to_wire(),
                                   leases=[lease.to_wire() for lease in granted] if request.count is not None else [],
                                   detail=detail)

    async def ask_corpus(request: CorpusAskRequest) -> CorpusAskResponse:
        """A hotkey's ask on this job priced by auction (``corpus.token_auction``)."""
        def refused(reason, detail: dict | None = None) -> CorpusAskResponse:
            return CorpusAskResponse(accepted=False, reason=str(getattr(reason, "value", reason)),
                                     detail=detail or {})

        stale = _fresh(request)
        if stale is not None:
            return refused(stale, {"now": int(time.time())} if stale == "stale_request" else None)
        gated = await _lease_gate(request)
        if gated is not None:
            return refused(gated.reason, gated.detail)
        mismatch = await _dtype_refusal(request)
        if mismatch is not None:
            return refused(CorpusRejectReason.DTYPE_MISMATCH, mismatch)
        _take_nonce(request)
        if auction is None:
            return refused("not_priced_by_auction")
        why = await _off_loop(auction, auction.post_ask, request.miner_hotkey,
                              request.micro_alpha_per_mtoken / 1e6, request.capacity, swap=bool(request.swap))
        if why is not None:
            # A contract's refusal says when its window ends.
            return refused(why, await asyncio.to_thread(auction.view, request.miner_hotkey)
                           if _priced_by_contract(auction) else None)
        return CorpusAskResponse(accepted=True, reason="accepted",
                                 detail=await _off_loop(auction, auction.view, request.miner_hotkey))

    async def exit_corpus(request: CorpusExitRequest) -> CorpusAskResponse:
        """A hotkey leaves its contract on this job priced by contract, with notice (``OrderContracts.exit``)."""
        if not _priced_by_contract(auction):
            raise HTTPException(status_code=404, detail="not_contracted_pricing")
        stale = _fresh(request)
        if stale is not None:
            return CorpusAskResponse(accepted=False, reason=stale,
                                     detail={"now": int(time.time())} if stale == "stale_request" else {})
        gated = await _lease_gate(request)
        if gated is not None:
            return CorpusAskResponse(accepted=False, reason=gated.reason, detail=gated.detail)
        _take_nonce(request)
        why = await asyncio.to_thread(auction.exit, request.miner_hotkey)
        return CorpusAskResponse(accepted=why is None, reason=why or "accepted",
                                 detail=await asyncio.to_thread(auction.view, request.miner_hotkey))

    async def standing_ask_corpus(request: CorpusStandingAskRequest) -> CorpusAskResponse:
        """A hotkey's standing offer on this job's market (``miner_standing.Standing.post_standing``): its bid in
        every contract window of the market it posts nothing in; capacity 0 withdraws it."""
        from reliquary.corpus.miner_standing import operator_id, shared_standing
        from reliquary.corpus.token_auction import market_key

        def refused(reason, detail: dict | None = None) -> CorpusAskResponse:
            return CorpusAskResponse(accepted=False, reason=str(getattr(reason, "value", reason)),
                                     detail=detail or {})

        spec = job if job is not None else await _read_job_checked()
        if not _priced_by_contract(auction) or spec is None or market_key(spec) != request.market:
            raise HTTPException(status_code=404, detail="unknown_market")
        stale = _fresh(request)
        if stale is not None:
            return refused(stale, {"now": int(time.time())} if stale == "stale_request" else None)
        if verify_lease_signature is None:
            return refused(CorpusRejectReason.SIGNATURE_UNVERIFIABLE)
        try:
            verified = verify_lease_signature(request)
        except CorpusSignatureUnavailable:
            return refused(CorpusRejectReason.SIGNATURE_UNVERIFIABLE)
        if not verified:
            return refused(CorpusRejectReason.BAD_SIGNATURE)
        gated = await _hotkey_refusal(request.miner_hotkey)
        if gated is not None:
            return refused(gated)
        _take_nonce(request)
        alpha = request.micro_alpha_per_mtoken / 1e6

        def post() -> str | None:
            # The coldkey read may block; unknown, the hotkey is its own operator (as ``CorpusAuditor._operator``).
            return shared_standing().post_standing(
                request.miner_hotkey, operator_id(request.miner_hotkey, coldkey_of), request.market, alpha,
                request.capacity, issued_at=request.issued_at)

        if await asyncio.to_thread(post) is not None:
            # Not newer than the offer kept for the market: a replay or a late older post.
            raise HTTPException(status_code=409, detail="stale_ask")
        return CorpusAskResponse(accepted=True, reason="withdrawn" if request.capacity == 0 else "accepted",
                                 detail={"market": request.market, "price_alpha_per_mtoken": alpha,
                                         "capacity": request.capacity})

    def auction_view(hotkey: str | None = None) -> dict | None:
        """The job's public auction rounds (with ``hotkey``, its own contract or allowance and debt, as
        ``/rl/auction?hotkey=``), or None when it is not priced by auction. Unsigned: priced by contract, only
        whether ``hotkey`` holds a contract and its state (its sealed terms come with its signed calls). Callers run
        it through ``_off_loop`` (or the listing's thread)."""
        if auction is None:
            return None
        if hotkey and _priced_by_contract(auction):
            return auction.view(hotkey, own=False)
        return auction.view(hotkey) if hotkey else auction.view()

    async def release_corpus_lease(request: CorpusLeaseReleaseRequest) -> CorpusLeaseResponse:
        refused = await _lease_gate(request)
        if refused is not None:
            return refused
        job = await _read_job_checked()
        if job is None:
            return _lease_refused(CorpusRejectReason.JOB_UNKNOWN, {"job_id": job_id})
        leases = _leases(job)
        released = leases.release(request.miner_hotkey, request.lease_id)
        unservable = leases.take_unservable()
        if unservable:
            # Prompts every miner hands back (a base prompt past their context): exhausted, so the order completes.
            try:
                changed = await exhaust_draw_slots(store, job, unservable)
                logger.warning("corpus job %s: %d unservable slot(s) exhausted: %s", job_id, changed,
                               unservable[:8])
            except Exception:
                logger.exception("corpus job %s: unservable slots %s not written; retried at the next release",
                                 job_id, unservable[:8])
                leases.requeue_unservable(unservable)
        return CorpusLeaseResponse(leased=False, reason="released" if released else "lease_unknown")

    # Mounted like submit when this router serves alone (tests, a single job); the jobs router dispatches to them.
    router.add_api_route(LEASE_PATH, lease_corpus, methods=["POST"], response_model=CorpusLeaseResponse)
    router.add_api_route(LEASE_RELEASE_PATH, release_corpus_lease, methods=["POST"],
                         response_model=CorpusLeaseResponse)
    router.add_api_route(ASK_PATH, ask_corpus, methods=["POST"], response_model=CorpusAskResponse)
    router.lease_corpus = lease_corpus
    router.release_corpus_lease = release_corpus_lease
    router.ask_corpus = ask_corpus
    router.exit_corpus = exit_corpus
    router.standing_ask_corpus = standing_ask_corpus
    router.auction_view = auction_view
    router.auction = auction
    router.draw_leases = leases_by_job
    if lease_held is not None and job is not None and has_draw(job):
        # From now: a hold after a restart stops the clock of the leases restored, before any route reads them.
        _leases(job)

    def sync_lease_clock() -> None:
        leases = leases_by_job.get(job_id)
        if leases is not None:
            leases.expire()

    router.sync_lease_clock = sync_lease_clock
    router.slots_remaining = slots_remaining
    # The handlers themselves, so `build_corpus_jobs_router` can dispatch to
    # this job without a second copy of any of them.
    router.corpus_job = corpus_job
    router.corpus_cursor = corpus_cursor
    router.submit_corpus = submit_corpus
    router.corpus_next = corpus_next
    router.corpus_open = corpus_open
    router.skip_corpus = skip_corpus
    router.ledger_lock = ledger_lock
    router.recover_records = recover_records
    # How many decisions wait for the next ledger turn.
    router.ledger_waiting = lambda: len(turn_queue)
    # Who may still deliver a twin once every slot is taken (the judge's close, `OrderJudgeFront`).
    router.open_twin_hotkeys = lambda: (set() if leases_by_job.get(job_id) is None
                                        else leases_by_job[job_id].open_twin_hotkeys())
    # A cancelled HTTP handler can leave a taken turn and its durable record
    # write running. Retirement must include those tasks, not only handlers.
    router.admission_pending = lambda: bool(
        turn_queue
        or any(not task.done() for task in committer)
        or any(not task.done() for task in finishing)
        or bool(record_arrivals)
    )
    return router


class CorpusJobRoutes:
    """The jobs one app serves, changeable while it serves: a hot-added job's
    router joins, a retired job stops admitting and later leaves.

    ``default`` is the job the legacy paths answer for: the first one wired
    at boot, kept for the life of the process.
    """

    def __init__(self, routers: Mapping[str, APIRouter] | None = None, *,
                 default: str | None = None) -> None:
        self.routers: dict[str, APIRouter] = dict(routers or {})
        self.contracts: dict[str, Any] = {}
        # Each job's prompt source: an eval job's names the set miners fetch.
        self.prompt_sources: dict[str, str] = {}
        # Each job's spec, when the caller gave it: what `orders` tells miners of it.
        self.specs: dict[str, Any] = {}
        self.retired: set[str] = set()
        self.paused: set[str] = set()
        # Jobs kept from miners until their condition holds (an order's audit executor ready).
        self.held: dict[str, Callable[[], bool]] = {}
        # Why a held job is held, when its holder says (e.g. ``no_gateway``).
        self.hold_reasons: dict[str, Callable[[], str | None]] = {}
        # Held jobs whose hold is checked every time, never released for good.
        self.unlatched: set[str] = set()
        # Per job, the hold reason that stops its leases' clock and lets a miner release a lease.
        self.lease_clock_reasons: dict[str, str] = {}
        # Handlers past the retired check. admission_pending also accounts for
        # taken turns that continue after their HTTP handler is cancelled.
        self.in_flight: collections.Counter = collections.Counter()
        self.default = default if default is not None else next(iter(self.routers), None)
        # The ss58 address signed-sandbox session requests are signed for, when this app serves sessions:
        # `JOBS_PATH` tells miners, so they need no ``--validator-hotkey``.
        self.sandbox_hotkey: str | None = None
        # Jobs the registry lists as served here but not wired yet (a restart re-wiring them, a hot add in
        # progress), and `booting`: the registry not read yet, so any unknown job may be one. A miner asking
        # for one hears 503 `job_not_ready` and retries; a 404 would stop it and cancel its running episodes.
        # `orders` lists the restoring ones, `JOBS_PATH` answers 503 while booting with nothing wired; the job set
        # bounds both (`corpus_hot_jobs.RESTORE_ATTEMPTS`, `RESTORE_SECONDS`).
        self.restoring: set[str] = set()
        self.booting = False

    def not_ready(self, job_id: Any) -> bool:
        """The job is not served yet but may be soon (`restoring`, `booting`)."""
        return (isinstance(job_id, str) and job_id not in self.routers and job_id not in self.retired
                and (self.booting or job_id in self.restoring))

    def unserved(self, job_id: Any) -> HTTPException:
        """What a miner hears for a job without a router: retry later, or not served here."""
        if self.not_ready(job_id):
            return HTTPException(status_code=503, detail=JOB_NOT_READY,
                                 headers={"Retry-After": str(NOT_READY_RETRY_SECONDS)})
        return HTTPException(status_code=404, detail="corpus_job_not_served")

    def add(self, job_id: str, router: APIRouter, *, contract: Any = None,
            prompt_source: str | None = None, spec: Any = None) -> None:
        self.routers[job_id] = router
        self.restoring.discard(job_id)
        self.contracts[job_id] = contract
        if spec is not None:
            self.specs[job_id] = spec
        if prompt_source is not None:
            self.prompt_sources[job_id] = prompt_source
        self.retired.discard(job_id)
        if self.default is None:
            self.default = job_id

    def retire(self, job_id: str) -> None:
        self.retired.add(job_id)
        end_contracts(self.routers.get(job_id))

    def hold(self, job_id: str, until: Callable[[], bool], *, why: Callable[[], str | None] | None = None,
             latch: bool = True) -> None:
        """Keep the job from miners, as paused, until ``until()`` first holds (then never again); ``why()``
        says why it is still held. ``latch=False``: held whenever ``until()`` is false, however often."""
        self.held[job_id] = until
        if latch:
            self.unlatched.discard(job_id)
        else:
            self.unlatched.add(job_id)
        if why is not None:
            self.hold_reasons[job_id] = why
        else:
            self.hold_reasons.pop(job_id, None)

    def is_held(self, job_id: str) -> bool:
        until = self.held.get(job_id)
        if until is None:
            return False
        try:
            if not until():
                return True
        except Exception:
            logger.exception("corpus job %s: its hold could not be checked; still held", job_id)
            return True
        if job_id in self.unlatched:
            return False
        # Pop: a lease route reads this from its worker thread too.
        self.held.pop(job_id, None)
        self.hold_reasons.pop(job_id, None)
        logger.info("corpus job %s: released to miners", job_id)
        return False

    def held_reason(self, job_id: str) -> str | None:
        """Why the job is held (``held`` when its holder gives no reason), or None once released."""
        if not self.is_held(job_id):
            return None
        why = self.hold_reasons.get(job_id)
        try:
            reason = why() if why is not None else None
        except Exception:
            logger.exception("corpus job %s: its hold reason could not be read", job_id)
            reason = None
        return reason or "held"

    def stop_lease_clock_on(self, job_id: str, reason: str) -> None:
        """While ``job_id`` is held for ``reason``, its leases' clock is stopped (``DrawLeases``)."""
        self.lease_clock_reasons[job_id] = reason

    def lease_clock_stopped(self, job_id: str) -> bool:
        reason = self.lease_clock_reasons.get(job_id)
        return reason is not None and self.held_reason(job_id) == reason

    def set_admission(self, job_id: str, admission: str) -> None:
        if admission == "paused":
            self.paused.add(job_id)
        elif admission == "open" and job_id not in self.retired:
            self.paused.discard(job_id)

    def remove(self, job_id: str) -> None:
        # Stays in `retired`: its miners keep hearing 410, not an unknown job.
        self.retired.add(job_id)
        end_contracts(self.routers.get(job_id))
        self.routers.pop(job_id, None)
        self.contracts.pop(job_id, None)
        self.prompt_sources.pop(job_id, None)

    def open_jobs(self) -> list[str]:
        return sorted(j for j in self.routers
                      if j not in self.retired and j not in self.paused and not self.is_held(j))

    def state_of(self, job_id: str) -> str:
        """What a miner may do on a served job: ``open`` (mine it), ``starting`` (held until its audit is
        ready: fetch the model), ``paused``, or ``draining`` (it admits nothing more)."""
        if job_id in self.retired:
            return ORDER_DRAINING
        if job_id in self.paused:
            return ORDER_PAUSED
        if self.is_held(job_id):
            return ORDER_STARTING
        return ORDER_OPEN

    def orders(self) -> list[dict]:
        """Every served job, open or not, with what a miner needs to choose one (`JOBS_PATH`), then the jobs still
        being wired (`restoring`): an order follower stops the miner of an order missing from two reads in a row,
        and a restart's wiring lasts longer than that."""
        listed = []
        for job_id in sorted(self.routers):
            spec = self.specs.get(job_id)
            entry = {"job_id": job_id, "state": self.state_of(job_id)}
            facts = {"model": getattr(spec, "checkpoint_repo", None),
                     "revision": getattr(spec, "checkpoint_revision", None),
                     "prompts": getattr(spec, "prompt_count", None),
                     "samples_per_prompt": getattr(spec, "slots_per_prompt", None),
                     "max_new_tokens": getattr(getattr(spec, "sampling", None), "max_new_tokens", None),
                     "max_prompt_tokens": getattr(spec, "max_prompt_tokens", None),
                     # What its miners must compute in (``JobSpec.dtype``).
                     "dtype": None if spec is None else job_dtype(spec)}
            entry.update({k: v for k, v in facts.items() if v is not None})
            view = getattr(self.routers[job_id], "auction_view", None)
            try:
                auction = view() if callable(view) else None
            except Exception:
                # Its pricing unknown for now: left out rather than told wrong.
                logger.exception("corpus job %s: its auction view failed", job_id)
            else:
                entry["pricing"] = auction.get("pricing", "auction") if auction is not None else "first_come"
                if auction is not None:
                    entry["auction"] = auction
            listed.append(entry)
        listed += [{"job_id": job_id, "state": ORDER_RESTORING}
                   for job_id in sorted(self.restoring) if self.not_ready(job_id)]
        return listed

    def admission_pending(self, job_id: str) -> bool:
        """A write handler or its detached ledger/record work is still running."""
        if self.in_flight[job_id]:
            return True
        router = self.routers.get(job_id)
        pending = getattr(router, "admission_pending", None)
        return bool(pending is not None and pending())

    async def recover_records(self, job_id: str) -> None:
        recover = getattr(self.routers.get(job_id), "recover_records", None)
        if recover is not None:
            await recover()

    @contextlib.asynccontextmanager
    async def admission(self, job_id: str, *, releasing: bool = False):
        """The job's router for one write, refused once retired, counted while it runs. ``releasing``: a lease
        given back, which a hold that stopped the leases' clock lets through."""
        if job_id in self.retired:
            raise HTTPException(status_code=410, detail=JOB_RETIRED)
        if job_id in self.paused or (self.is_held(job_id)
                                     and not (releasing and self.lease_clock_stopped(job_id))):
            raise HTTPException(status_code=409, detail="job_paused")
        router = self.routers.get(job_id)
        if router is None:
            raise self.unserved(job_id)
        self.in_flight[job_id] += 1
        try:
            yield router
        finally:
            self.in_flight[job_id] -= 1


JOB_RETIRED = "job_retired"
JOB_NOT_READY = "job_not_ready"
# `JOBS_PATH` before the registry is first read (`CorpusJobRoutes.booting`).
ORDERS_NOT_READY = "orders_not_ready"
NOT_READY_RETRY_SECONDS = 10
SUBMIT_SCOPED_PATH = "/corpus/jobs/{job_id}/submit"


def build_corpus_jobs_router(routers: Mapping[str, APIRouter] | CorpusJobRoutes, *,
                             legacy: bool | None = None) -> APIRouter:
    """The job-scoped reads over one ``build_corpus_router`` per served job.

    With several jobs (or ``legacy=True``) it also owns the legacy paths:
    submit dispatches on the request's ``job_id``, and the legacy reads answer
    for the default job (the FIRST in ``routers``: the job live miners already
    mine, so adding a job never halts them). ``routers`` may be a
    ``CorpusJobRoutes`` the caller keeps changing; a retired job's next, skip
    and submit answer 410 ``job_retired``.
    """
    routes = routers if isinstance(routers, CorpusJobRoutes) else CorpusJobRoutes(routers)
    if legacy is None:
        legacy = len(routes.routers) > 1

    def _cap_for(request: Request) -> int:
        # Read per request, so a hot-added job is covered at once: a scoped
        # path by its own job's cap, the legacy path by the largest served.
        served = routes.routers.get(request.path_params.get("job_id"))
        if served is not None:
            return getattr(served, "body_cap", MIN_SUBMIT_BODY_BYTES)
        return max([getattr(r, "body_cap", MIN_SUBMIT_BODY_BYTES) for r in routes.routers.values()]
                   + [MIN_SUBMIT_BODY_BYTES])

    router = APIRouter(route_class=_capped_route(_cap_for))

    def _served(job_id: str) -> APIRouter:
        served = routes.routers.get(job_id)
        if served is not None:
            return served
        if job_id in routes.retired:
            raise HTTPException(status_code=410, detail=JOB_RETIRED)
        raise routes.unserved(job_id)

    def _admitting(job_id: str) -> APIRouter:
        # Before any store is touched: a retired job admits nothing more.
        if job_id in routes.retired:
            raise HTTPException(status_code=410, detail=JOB_RETIRED)
        if job_id in routes.paused or routes.is_held(job_id):
            raise HTTPException(status_code=409, detail="job_paused")
        return _served(job_id)

    def _open_of(job_id: str) -> APIRouter:
        # A read, so a paused job answers; a retired one admits nothing more,
        # and its miners stop on the 410 instead of reading a map of slots.
        if job_id in routes.retired:
            raise HTTPException(status_code=410, detail=JOB_RETIRED)
        return _served(job_id)

    @router.get(JOBS_PATH)
    async def corpus_jobs() -> dict:
        if routes.booting and not routes.routers:
            # The registry not read yet and nothing wired (the order control's start): the list would miss every
            # order about to be wired, and an order follower counts such a read against the order it mines; a
            # failed read it retries. A validator that wired jobs before serving (the corpus validator) lists them.
            raise HTTPException(status_code=503, detail=ORDERS_NOT_READY,
                                headers={"Retry-After": str(NOT_READY_RETRY_SECONDS)})
        # ``jobs``: the ids open to mine now (older miners read it); ``orders``: every served job and its state.
        # Off the event loop when a contract or base job is served: its view runs its clock (state and standing).
        contract = any(_blocks(getattr(r, "auction", None)) for r in list(routes.routers.values()))
        listing = {"jobs": routes.open_jobs(),
                   "orders": await asyncio.to_thread(routes.orders) if contract else routes.orders()}
        if routes.sandbox_hotkey:
            listing["sandbox_hotkey"] = routes.sandbox_hotkey
        return listing

    @router.get(JOB_SCOPED_PATH)
    async def corpus_job_scoped(job_id: str) -> dict:
        return await _served(job_id).corpus_job()

    @router.get(CURSOR_SCOPED_PATH)
    async def corpus_cursor_scoped(job_id: str, hotkey: str) -> dict:
        return await _served(job_id).corpus_cursor(hotkey)

    @router.get(NEXT_SCOPED_PATH)
    async def corpus_next_scoped(job_id: str, hotkey: str) -> dict:
        return await _admitting(job_id).corpus_next(hotkey)

    @router.get(OPEN_SCOPED_PATH)
    async def corpus_open_scoped(job_id: str) -> JSONResponse:
        return await _open_of(job_id).corpus_open()

    @router.post(SKIP_SCOPED_PATH, response_model=CorpusSkipResponse)
    async def skip_corpus_scoped(job_id: str, request: CorpusSkipRequest) -> CorpusSkipResponse:
        # The path picks the job's router; that router still refuses a body
        # naming another job, so the two can never disagree silently.
        async with routes.admission(job_id) as served:
            return await served.skip_corpus(request)

    @router.post(LEASE_SCOPED_PATH, response_model=CorpusLeaseResponse)
    async def lease_corpus_scoped(job_id: str, request: CorpusLeaseRequest) -> CorpusLeaseResponse:
        async with routes.admission(job_id) as served:
            return await served.lease_corpus(request)

    @router.post(LEASE_RELEASE_SCOPED_PATH, response_model=CorpusLeaseResponse)
    async def release_corpus_lease_scoped(job_id: str, request: CorpusLeaseReleaseRequest) -> CorpusLeaseResponse:
        async with routes.admission(job_id, releasing=True) as served:
            return await served.release_corpus_lease(request)

    @router.post(ASK_SCOPED_PATH, response_model=CorpusAskResponse)
    async def ask_corpus_scoped(job_id: str, request: CorpusAskRequest) -> CorpusAskResponse:
        async with routes.admission(job_id) as served:
            return await served.ask_corpus(request)

    @router.post(EXIT_SCOPED_PATH, response_model=CorpusAskResponse)
    async def exit_corpus_scoped(job_id: str, request: CorpusExitRequest) -> CorpusAskResponse:
        # Through a hold or a pause: a miner may always leave.
        served = _served(job_id)
        return await served.exit_corpus(request)

    @router.post(STANDING_ASKS_PATH, response_model=CorpusAskResponse)
    async def standing_ask(request: CorpusStandingAskRequest) -> CorpusAskResponse:
        from reliquary.corpus.token_auction import market_key

        # Any served contract job of the market checks the offer: it is kept for the market, not for that job.
        for job_id in sorted(routes.routers):
            if job_id not in routes.retired and market_key(routes.specs.get(job_id)) == request.market:
                served = routes.routers[job_id]
                if (hasattr(served, "standing_ask_corpus")
                        and _priced_by_contract(getattr(served, "auction", None))):
                    return await served.standing_ask_corpus(request)
        raise HTTPException(status_code=404, detail="unknown_market")

    @router.get(AUCTION_SCOPED_PATH)
    async def auction_scoped(job_id: str, hotkey: str = Query("", max_length=64)) -> dict:
        served = _served(job_id)
        if hotkey and _priced_by_contract(getattr(served, "auction", None)):
            from reliquary.validator.rl_lease_routes import ss58_address

            if ss58_address(hotkey) is None:
                raise HTTPException(status_code=422, detail="hotkey_not_ss58")
        view = await _off_loop(getattr(served, "auction", None), served.auction_view, hotkey or None)
        if view is None:
            raise HTTPException(status_code=404, detail="not_priced_by_auction")
        return view

    @router.post(SUBMIT_SCOPED_PATH, response_model=CorpusSubmissionResponse)
    async def submit_corpus_scoped(
        job_id: str, request: CorpusSubmissionRequest
    ) -> CorpusSubmissionResponse:
        async with routes.admission(job_id) as served:
            return await served.submit_corpus(request)

    if not legacy:
        return router

    def _default() -> str:
        if routes.default is None:
            raise HTTPException(status_code=404, detail="corpus_job_not_served")
        return routes.default

    @router.get(JOB_PATH)
    async def corpus_job_legacy() -> dict:
        return await _served(_default()).corpus_job()

    @router.get(CURSOR_PATH)
    async def corpus_cursor_legacy(hotkey: str) -> dict:
        return await _served(_default()).corpus_cursor(hotkey)

    @router.get(NEXT_PATH)
    async def corpus_next_legacy(hotkey: str) -> dict:
        return await _admitting(_default()).corpus_next(hotkey)

    @router.get(OPEN_PATH)
    async def corpus_open_legacy() -> JSONResponse:
        return await _open_of(_default()).corpus_open()

    @router.post(SKIP_PATH, response_model=CorpusSkipResponse)
    async def skip_corpus_legacy(request: CorpusSkipRequest) -> CorpusSkipResponse:
        # Dispatched on the body, as submit is.
        if request.job_id in routes.retired:
            raise HTTPException(status_code=410, detail=JOB_RETIRED)
        if request.job_id not in routes.routers:
            return _refuse_skip(
                CorpusRejectReason.JOB_NOT_SERVED,
                {"job_id": request.job_id, "serves": routes.open_jobs()},
            )
        async with routes.admission(request.job_id) as target:
            return await target.skip_corpus(request)

    async def _lease_target(request):
        if request.job_id in routes.retired:
            raise HTTPException(status_code=410, detail=JOB_RETIRED)
        if request.job_id not in routes.routers:
            return None
        return request.job_id

    @router.post(LEASE_PATH, response_model=CorpusLeaseResponse)
    async def lease_corpus_legacy(request: CorpusLeaseRequest) -> CorpusLeaseResponse:
        # Dispatched on the body, as submit is.
        if await _lease_target(request) is None:
            return CorpusLeaseResponse(leased=False, reason=CorpusRejectReason.JOB_NOT_SERVED.value,
                                       detail={"job_id": request.job_id, "serves": routes.open_jobs()})
        async with routes.admission(request.job_id) as target:
            return await target.lease_corpus(request)

    @router.post(LEASE_RELEASE_PATH, response_model=CorpusLeaseResponse)
    async def release_corpus_lease_legacy(request: CorpusLeaseReleaseRequest) -> CorpusLeaseResponse:
        if await _lease_target(request) is None:
            return CorpusLeaseResponse(leased=False, reason=CorpusRejectReason.JOB_NOT_SERVED.value,
                                       detail={"job_id": request.job_id, "serves": routes.open_jobs()})
        async with routes.admission(request.job_id, releasing=True) as target:
            return await target.release_corpus_lease(request)

    @router.post(SUBMIT_PATH, response_model=CorpusSubmissionResponse)
    async def submit_corpus(request: CorpusSubmissionRequest) -> CorpusSubmissionResponse:
        # As a single job's route does: refused before any store is touched.
        if request.job_id in routes.retired:
            raise HTTPException(status_code=410, detail=JOB_RETIRED)
        if request.job_id not in routes.routers:
            return _refuse(
                CorpusRejectReason.JOB_NOT_SERVED,
                {"job_id": request.job_id, "serves": routes.open_jobs()},
            )
        async with routes.admission(request.job_id) as target:
            return await target.submit_corpus(request)

    return router


__all__ = [
    "ASK_PATH",
    "ASK_SCOPED_PATH",
    "AUCTION_SCOPED_PATH",
    "CURSOR_PATH",
    "CURSOR_SCOPED_PATH",
    "EXIT_SCOPED_PATH",
    "CorpusJobRoutes",
    "CorpusPromptSourceError",
    "JOB_RETIRED",
    "CorpusSignatureUnavailable",
    "EnvironmentPromptJob",
    "JOBS_PATH",
    "NEXT_PATH",
    "NEXT_SCOPED_PATH",
    "OPEN_CACHE_SECONDS",
    "OPEN_MAX_PROMPTS",
    "LEASE_PATH",
    "LEASE_RELEASE_PATH",
    "LEASE_RELEASE_SCOPED_PATH",
    "LEASE_SCOPED_PATH",
    "OPEN_PATH",
    "OPEN_SCOPED_PATH",
    "SKIP_PATH",
    "SKIP_SCOPED_PATH",
    "STANDING_ASKS_PATH",
    "JOB_PATH",
    "JOB_SCOPED_PATH",
    "LEDGER_SCHEMA",
    "LEDGER_SCHEMA_V1",
    "LEDGER_SCHEMA_V2",
    "LEDGER_SCHEMA_V3",
    "LedgerState",
    "MAX_RESOLVED_PROMPT_SOURCES",
    "LedgerSnapshotError",
    "PromptFidelity",
    "RECORD_SCHEMA",
    "SEAL_THRESHOLD",
    "SEGMENT_MAX",
    "SUBMIT_PATH",
    "SUBMIT_SCOPED_PATH",
    "SeenIndex",
    "SeenView",
    "SegmentRef",
    "SingleTurnPromptJob",
    "SingleTurnPromptRenderer",
    "ChatTemplatePromptRenderer",
    "CHAT_TEMPLATE_RENDERERS",
    "build_corpus_jobs_router",
    "build_corpus_router",
    "downgrade_ledgers_v1",
    "ensure_ledgers_v2",
    "migrate_ledgers_at_startup",
    "verify_ledgers",
    "ledger_snapshot",
    "prompt_job_for_spec",
    "rebuild_ledgers",
    "recover_pending_records",
    "seal_chunks",
    "refuse_unsigned_corpus_submissions",
    "renderer_for_job",
    "resolve_prompt_source",
]
