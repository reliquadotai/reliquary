"""What one corpus generation job declares, and the one rule for reading it.

A job is not an ``Environment``: that protocol couples prompt generation to a
reward because in RL the reward is the product. Here the grader only decides
corpus membership, never payment, so the two are independent.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import math
import re
from typing import Any

# Pure: a prefix test on the prompt source, loading nothing.
from reliquary.env_catalog import CATALOG as ENV_CATALOG
from reliquary.eval.prompt_source import is_eval_source

JOB_SCHEMA = "reliquary/corpus-job/v1"

# The wire's own bounds, duplicated here the way the reject reasons are, so this
# module stays free of pydantic like the rest of the pure layer; the schema test
# pins them equal. A job declared above either one sells slots that no valid
# request can fill, so it is refused at declaration rather than once per 422.
MAX_COMPLETION_TOKENS = 131072
MAX_COMPLETIONS_PER_SUBMISSION = 64

# The terminator counts toward the token budget, so a floor of 1 is a floor of
# nothing: a completion of just the eos id has empty text, clears every check,
# and is paid a slot for a corpus row with nothing in it. Two is the smallest
# floor that leaves one token behind.
MIN_NEW_TOKENS_FLOOR = 2

PROMPT_ORDER_MINER_WALK = "miner_walk"
PROMPT_ORDER_FREE = "free"
PROMPT_ORDERS = frozenset({PROMPT_ORDER_MINER_WALK, PROMPT_ORDER_FREE})

# `\Z`, not `$`: `$` also matches before a trailing newline, and a job id is
# interpolated into an object key by the job store, which has no strip of its own.
JOB_ID_RE = re.compile(r"\A[a-z0-9][a-z0-9-]{0,62}\Z")
_SHA256_RE = re.compile(r"\A[0-9a-f]{64}\Z")

_SAMPLING_FIELDS = ("temperature", "top_p", "top_k", "min_new_tokens", "max_new_tokens", "n")
_FILTER_FIELDS = ("grader_id", "threshold")
_JOB_FIELDS = (
    "schema",
    "job_id",
    "checkpoint_repo",
    "checkpoint_revision",
    "checkpoint_sha256",
    "prompt_source",
    "prompt_count",
    "renderer_id",
    "eos_token_id",
    "sampling",
    "slots_per_prompt",
    "filter",
    "prompt_order",
    "deadline_round",
)
# Optional, and written only when it differs from its default, so every
# manifest that predates it stores and hashes byte-identically. A binary that
# predates it refuses a manifest carrying it (unknown field): miners and
# validators of a job with ``prompt_start > 0`` need a build that knows it.
_OPTIONAL_JOB_FIELDS = ("prompt_start", "seed", "submit", "episode", "judge", "max_prompt_tokens", "dtype", "market")
# The dtype miners generate in and the audit scores in. Absent: bfloat16, so every manifest before it hashes as
# before; a binary that predates it refuses a float16 manifest (unknown field). float16 is for forced-draw jobs only:
# a toploc proof's thresholds are bfloat16's.
DEFAULT_DTYPE = "bfloat16"
DTYPES = ("bfloat16", "float16")
# Miners size their engine to this allowance plus the completion budget. A single-turn draw can
# use the remainder of its audit item's sequence for the prompt.
MAX_JOB_PROMPT_TOKENS = 131072
MAX_DRAWN_SEQUENCE_TOKENS = 262144
# A forced-draw job's judge (``corpus.eval_draw.judge``): how far a sample may stray from its draw.
_JUDGE_FIELDS = ("floor_rate", "grace", "gap_tolerance", "terminal_gap", "edge_margin")
MIN_JUDGE_FLOOR_RATE = 0.5
MAX_JUDGE_GRACE = 64
MAX_JUDGE_GAP = 64.0
MAX_JUDGE_EDGE_MARGIN = 0.5
DEFAULT_EDGE_MARGIN = 0.15


@dataclass(frozen=True, slots=True)
class DrawJudge:
    """The thresholds a forced-draw sample is judged under: at most ``1 - floor_rate`` of its drawn positions
    missed (``grace`` misses always allowed, up to a quarter of a short sample), every miss within
    ``gap_tolerance`` of the pick's Gumbel score, the last token within ``terminal_gap``. Under a warp (top-k,
    top-p, min-p) a cut that moved by ``edge_margin`` (``forced_sampling.Warp.widened``) is drift, not an edit.
    ``far_rate``: the share of positions that may be far misses (``eval_draw.EVAL_EDIT_FAR_MISSES`` a sample when 0),
    which are then never charged; the market's own setting, not a contract field."""

    floor_rate: float
    grace: int
    gap_tolerance: float
    terminal_gap: float
    edge_margin: float = 0.15                 # DEFAULT_EDGE_MARGIN
    far_rate: float = 0.0

    def to_contract(self) -> dict[str, Any]:
        """Every threshold; ``edge_margin`` only when not the default, so a judge written before it hashes the same."""
        return {name: getattr(self, name) for name in _JUDGE_FIELDS
                if name != "edge_margin" or self.edge_margin != DEFAULT_EDGE_MARGIN}


# Today's values: honest bf16 / fp32-head miners lose 0.1-0.3 % of samples on Qwen3.8-27B at every warp tested
# (2026-10-31); a job that keeps them writes no ``judge`` and hashes as before. The edge margin covers the honest
# top-p drift measured there (validator mass before a token the miner kept: up to p + 0.03 at p 0.95, p + 0.13
# at p 0.8).
DEFAULT_DRAW_JUDGE = DrawJudge(floor_rate=0.98, grace=8, gap_tolerance=4.0, terminal_gap=3.0,
                               edge_margin=DEFAULT_EDGE_MARGIN)

# The one value of `submit`: submissions go to the job's own scoped route
# (order jobs, on the order control); absent, to the legacy `/corpus/submit`.
SUBMIT_SCOPED = "scoped"

# An agentic (multi-turn) job: what one episode is and how it is bounded
# (spec §6). Gate M3 measured 60,000 tokens of prompt + trajectory as the most
# one 80 GB audit GPU prefills in one pass.
MAX_EPISODE_TOTAL_TOKENS = 60000
MAX_EPISODE_TURNS = 64
EPISODE_STOPS = ("agent_completed", "max_turns", "context_length")
# A suite episode (design 2026-10-13): one task of an episode environment of
# the registry, replayed by the validator itself, so it has no verifiers pin
# and no failed-replay draw. `reliquary-suite` is a package name only a binary
# that knows the harness accepts: an older one refuses the manifest.
SUITE_PACKAGE = "reliquary-suite"
SUITE_HARNESS = "suite"
SUITE_STOPS = ("agent_completed", "max_turns")
# A suite turn's whole text, reasoning included, is one ``GeneratedAction``,
# which refuses more than ``MAX_ACTION_BYTES`` (16 KiB,
# reliquary.environment.agentic.types; not imported: this module loads
# nothing). A turn that hits its token cap must still fit, or the miner's
# episode dies on it (the 2026-10-13 GPU trial lost one at 4096 tokens). Five
# bytes a token is past what Qwen's tokenizer averages on reasoning, JSON and
# code, so the largest per-turn cap a suite job takes is 3276 tokens.
SUITE_ACTION_BYTES = 16 * 1024
SUITE_BYTES_PER_TOKEN = 5
MAX_SUITE_TOKENS_PER_TURN = SUITE_ACTION_BYTES // SUITE_BYTES_PER_TOKEN
SWE_PACKAGE = "reliquary-swe"
# Envs served through the sandbox's verifiers bridge that an eval job may run besides
# reliquary-swe: signed only, eval only, read through `episode.bridge` (the gateway's
# options and image lock), as an RL run reads its bridged envs. Every process that serves
# such a job still needs the package installed at the episode's pinned identity
# (`agentic_swe.sandbox_support_refusal`): naming one here only lets a manifest carry it.
# The environment catalog's ``bridged`` packages (``reliquary.env_catalog``).
BRIDGED_EVAL_PACKAGES = frozenset(name for name, env in ENV_CATALOG.items() if env.bridged)
# A customer's agentic version (docs/design/2026-11-29-agentic-customer-envs.md): its package is never installed
# here. The episode names it in `episode.customer` ({env_id, tasks_sha256, image}); its tasks are read from its
# frozen files (the env hub's `open_source` on our hosts, `customer_env.hub`; a miner's from the order control serving
# its job, `customer_env.frozen.job_tasks_reader`), the gateway serves it as the env "customer" at the split
# `<account>/<name>@<sha256>`, and `episode.env.version` is the sha256 of its tasks.
CUSTOMER_PACKAGE = "customer"
EPISODE_ENV_PACKAGES = frozenset({SWE_PACKAGE, SUITE_PACKAGE, CUSTOMER_PACKAGE}) | BRIDGED_EVAL_PACKAGES
EPISODE_HARNESSES = frozenset({"bash", SUITE_HARNESS})
# The packages each harness runs: never mixed.
_HARNESS_PACKAGES = {"bash": frozenset({SWE_PACKAGE, CUSTOMER_PACKAGE}) | BRIDGED_EVAL_PACKAGES,
                     SUITE_HARNESS: frozenset({SUITE_PACKAGE})}
_EPISODE_FIELDS = ("env", "harness", "renderer", "verifiers", "max_turns",
                   "max_tokens_per_turn", "max_total_tokens", "replay_fraction_failed")
_EPISODE_ENV_FIELDS = ("package", "version", "split", "num_images")
_SUITE_EPISODE_FIELDS = ("env", "harness", "renderer", "max_turns", "max_tokens_per_turn",
                         "max_total_tokens")
_SUITE_ENV_FIELDS = ("package", "name", "version", "split")
_ENV_NAME_RE = re.compile(r"\A[a-z0-9][a-z0-9_]{0,127}\Z")
_COMMIT_RE = re.compile(r"\A[0-9a-f]{40}\Z")
# A `renderers` template, or a family the harness renders itself (`reliquary-harness:qwen4@1`, native@1 only)
_RENDERER_RE = re.compile(r"\A(?:renderers:[a-z0-9.]+@\d+\.\d+\.\d+|reliquary-harness:[a-z0-9.]+@\d+)\Z")

# How an episode's environment steps are trusted. "replay" (the default, never
# written, so every manifest that predates it hashes byte-identically): the miner
# runs the box and grade executors replay it. "signed_sandbox": every step runs on
# our reliquary-sandbox machines and the validator verifies the signed transcript.
EXECUTION_REPLAY = "replay"
EXECUTION_SIGNED_SANDBOX = "signed_sandbox"
EXECUTIONS = frozenset({EXECUTION_REPLAY, EXECUTION_SIGNED_SANDBOX})
_EPISODE_OPTIONAL_FIELDS = ("execution", "sandbox", "harness_spec", "bridge", "customer", "profile",
                            "limit_cut_fails", "action_schema", "mcp_tools")
# `action_schema` (an OpenEnv version's episode under openenv-step@2 only, so every other manifest hashes as before):
# the version's action JSON schema, which the step tool shows as its parameters on every side
# (`agentic_swe.job_turn_renderer`).
ACTION_SCHEMA_HARNESS_VERSION = "2"
MAX_ACTION_SCHEMA_BYTES = 64 * 1024
# `mcp_tools` (an MCP env server's episode under openenv-mcp@1 only): the env's tools/list, which the model is shown.
MAX_MCP_TOOLS = 256
MAX_MCP_TOOLS_BYTES = 256 * 1024
# `bridge` (a bridged eval env's only, so every other manifest hashes as before): the
# options the gateway serves the env with and the digest of its image lock.
_BRIDGE_FIELDS = ("options", "image_lock_sha256")
_CUSTOMER_FIELDS = ("env_id", "tasks_sha256", "image")
# `harness_spec` (written only when set, so every manifest that predates it hashes
# byte-identically): the reliquary-harness spec the bash harness renders with, pinned by
# digest. Absent, the compatibility harness bash-vf-b2e4e81@1. The binaries check it
# against what they serve (`agentic_swe.harness_pin_refusal`); this module loads nothing.
_HARNESS_SPEC_FIELDS = ("id", "version", "digest")


@dataclass(frozen=True, slots=True)
class EpisodeProfile:
    """A named run configuration an eval episode may declare (`episode.profile`, written only
    when set, so every other manifest hashes as before). It lifts the default turn and context
    ceilings for one harness on one package, and pins what makes a score comparable."""

    harness: tuple[str, str]          # (id, version) of the reliquary-harness spec
    package: str
    max_turns: int
    max_total_tokens: int
    per_call_timeout_s: int
    # The sandbox wall budget at least: an infra limit (a slow GPU, a busy gateway) must not cut
    # an episode the model would have finished within its own limits. The CPU budget is at least
    # the wall budget too: CPU time depends on the gateway's hardware, an infra limit.
    min_wall_s: int
    # Episodes cut by a model limit (turns, context, the box's call or transcript budget)
    # score 0 in the headline, as the reference leaderboard counts them. Infra ends (wall time,
    # a lost miner or gateway) score nothing: the slot is redone, on the same public draw.
    limit_cut_fails: bool


# The SWE-bench bash-only leaderboard (swebench.com, mini-SWE-agent's
# config/benchmarks/swebench.yaml): step_limit 250, 60 s per command, the model's own context
# (capped here at 128k), a run that hits a limit submits nothing.
SWEBENCH_BASH_ONLY = "swebench-bash-only"
# The Terminal-Bench 2.x leaderboard (harbor-framework/terminal-bench-2-1, Terminus 2): no step
# cap of its own (the task's agent timeout bounds a trial, 360 to 12,000 s, which the bridge
# takes from the task as the episode's wall budget), the model's context (capped at 128k), 600 s
# per command (Terminus never blocks on a command; ours run to completion within one call); 250
# turns, the corpus wire's ceiling (the 128k context ends a run long before).
TERMINAL_BENCH_TERMINUS_2 = "terminal-bench-terminus-2"
EPISODE_PROFILES = {
    SWEBENCH_BASH_ONLY: EpisodeProfile(harness=("mini-swe", "2"), package="reliquary-swe",
                                       max_turns=250, max_total_tokens=131072,
                                       per_call_timeout_s=60, min_wall_s=14400,
                                       limit_cut_fails=True),
    TERMINAL_BENCH_TERMINUS_2: EpisodeProfile(harness=("terminus-2", "1"),
                                              package="reliquary-terminal-bench",
                                              max_turns=250, max_total_tokens=131072,
                                              per_call_timeout_s=600, min_wall_s=12000,
                                              limit_cut_fails=True),
}
# The largest bounds any episode may declare (the wire's, `protocol.corpus_submission`).
EPISODE_TURNS_CEILING = max([MAX_EPISODE_TURNS, *(p.max_turns for p in EPISODE_PROFILES.values())])
EPISODE_TOKENS_CEILING = max([MAX_EPISODE_TOTAL_TOKENS,
                              *(p.max_total_tokens for p in EPISODE_PROFILES.values())])
# Why an episode stopped before the agent submitted: a profile with limit_cut_fails scores it 0.
LIMIT_STOPS = ("max_turns", "context_length")
# The machine's budget closes (signed final `budget_exhausted`, stop `episode_closed`) the model's
# own calls caused: under such a profile a scored 0, never an unpaid redo. Wall time (`expired`)
# and CPU time (`cpu_s`, which depends on the gateway's hardware) are infra: the slot is redone.
MODEL_BUDGET_REASONS = frozenset({"max_calls", "transcript_bytes"})


def limit_cuts_fail(episode) -> bool:
    """Whether the episode scores a run cut by a model limit as a failure: its profile says so,
    or it states its limits directly with `limit_cut_fails` (design 2026-11-14)."""
    if getattr(episode, "limit_cut_fails", False) is True:
        return True
    profile = getattr(episode, "profile", None)
    return profile is not None and EPISODE_PROFILES[profile].limit_cut_fails


def scores_model_closes(episode) -> bool:
    """Whether a run closed on a model budget (`MODEL_BUDGET_REASONS`) is a scored 0 row."""
    return limit_cuts_fail(episode)


def model_closed(episode, status: Any, reason: Any) -> bool:
    """A machine final this episode submits as a scored 0: a budget the model spent."""
    return (scores_model_closes(episode) and status == "budget_exhausted"
            and reason in MODEL_BUDGET_REASONS)
_HARNESS_NAME_RE = re.compile(r"\A[a-z0-9][a-z0-9.-]{0,63}\Z")
_SANDBOX_FIELDS = ("env", "env_package", "tools", "sandbox_commit", "budgets")
SANDBOX_BUDGET_FIELDS = ("max_calls", "per_call_timeout_s", "cpu_s", "wall_s",
                         "memory_bytes", "pids", "disk_bytes")
# The gateway's default caps (reliquary-sandbox docs/deployment.md, EPISODE_MAX_*):
# a job above them could never open an episode.
_SANDBOX_BUDGET_BOUNDS = {"max_calls": 512, "per_call_timeout_s": 600, "cpu_s": 3600,
                          "wall_s": 14400, "memory_bytes": 8 * 1024**3, "pids": 1024,
                          "disk_bytes": 10 * 1024**3}
# verifiers' bash harness always offers bash; edit is optional. Record 0 signs the
# tools sorted and unique, so these are the only spellings it can carry. `step` alone is an env server's
# episode (an OpenEnv customer version, tools version reliquary-tools/2), played by harness openenv-step@1.
# `functions` alone is the task's env functions (reliquary-tools/3), on any env, played by a native harness only.
_SANDBOX_TOOL_SETS = (["bash"], ["bash", "edit"], ["step"], ["functions"])
STEP_TOOLS = ("step",)
FUNCTIONS_TOOLS = ("functions",)
NATIVE_HARNESS = "native"   # a harness rendering the env's functions in the order model's family template
STEP_HARNESS = "openenv-step"
STEP_HARNESSES = (STEP_HARNESS, "openenv-step-vl")  # the second shows image observations to a vision model
# An MCP env server's episode may instead show the env's own tools (`episode.mcp_tools`), each call sent as one step.
MCP_HARNESSES = ("openenv-mcp", "openenv-mcp-vl")
# record 0's env_package for an env served through the verifiers bridge:
# `<distribution>==<version>+g<first 16 hex of the code digest>.vfb<bridge version>`.
_ENV_PACKAGE_SUFFIX_RE = re.compile(r"\A[^=+\s]+\+g[0-9a-f]{16}\.vfb[1-9][0-9]*\Z")
# record 0's env_package for a customer version: the gateway entry's distribution,
# `<distribution>==<version>+g<first 16 hex of the code digest>` (one value for every version).
_CUSTOMER_ENV_PACKAGE_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]*==[^=+\s]+\+g[0-9a-f]{16}\Z")


class JobError(ValueError):
    """The manifest does not describe a job this code can run."""


def _check_split(split: Any, eval_job: bool) -> None:
    """A training job runs its environment's `train` split; an eval job (its
    prompt_source names a frozen eval set) runs the split its set references, any
    one. Which split that is, and that the set's rows name it, is checked where
    the job is resolved (`reliquary.eval.rows.row_map`): this layer is pure. A
    release that predates eval jobs refuses every split but `train`, so an old
    miner fails closed on an eval job's manifest."""
    if not isinstance(split, str) or not split:
        raise JobError(f"episode.env.split must be a split name, got {split!r}")
    if not eval_job and split != "train":
        raise JobError(f"episode.env.split must be 'train', got {split!r}")


def _check_catalog_split(split: str, eval_job: bool, environment: str) -> None:
    """``environment`` (a package or a suite env) in the environment catalog: a training job needs live batch
    rows on its split, and an eval job never runs a split the catalog gives to training only."""
    entry = ENV_CATALOG.get(environment)
    if entry is None:
        return
    uses = {r.use for r in entry.rows if r.split in (split, "*") and r.live}
    if not eval_job and "batch" not in uses:
        raise JobError(f"{environment!r} split {split!r} has no batch rows in the environment catalog")
    if eval_job and uses and "eval" not in uses:
        raise JobError(f"{environment!r} split {split!r} is a training split ({', '.join(sorted(uses))}): "
                       "an eval job never runs it")


def _judge(raw) -> DrawJudge:
    if "judge" not in raw:
        return DEFAULT_DRAW_JUDGE
    body = raw["judge"]
    if not isinstance(body, Mapping) or set(body) - {"edge_margin"} != set(_JUDGE_FIELDS) - {"edge_margin"}:
        raise JobError(f"judge must be an object with exactly {list(_JUDGE_FIELDS)} (edge_margin optional), "
                       f"got {body!r}")
    body = {"edge_margin": DEFAULT_EDGE_MARGIN, **body}
    numbers = {}
    for name in ("floor_rate", "gap_tolerance", "terminal_gap", "edge_margin"):
        value = body[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise JobError(f"judge.{name} must be a finite number, got {value!r}")
        numbers[name] = float(value)
    grace = body["grace"]
    if isinstance(grace, bool) or not isinstance(grace, int) or not 0 <= grace <= MAX_JUDGE_GRACE:
        raise JobError(f"judge.grace must be an integer in [0, {MAX_JUDGE_GRACE}], got {grace!r}")
    if not MIN_JUDGE_FLOOR_RATE <= numbers["floor_rate"] <= 1.0:
        raise JobError(f"judge.floor_rate must be in [{MIN_JUDGE_FLOOR_RATE}, 1], got {numbers['floor_rate']}")
    for name in ("gap_tolerance", "terminal_gap"):
        if not 0.0 < numbers[name] <= MAX_JUDGE_GAP:
            raise JobError(f"judge.{name} must be in (0, {MAX_JUDGE_GAP}], got {numbers[name]}")
    if not 0.0 <= numbers["edge_margin"] <= MAX_JUDGE_EDGE_MARGIN:
        raise JobError(f"judge.edge_margin must be in [0, {MAX_JUDGE_EDGE_MARGIN}], got {numbers['edge_margin']}")
    return DrawJudge(numbers["floor_rate"], grace, numbers["gap_tolerance"], numbers["terminal_gap"],
                     numbers["edge_margin"])


def draw_judge_from(partial: Mapping[str, Any]) -> DrawJudge:
    """A judge from some of its fields, the others at their defaults (``jobs create --draw-judge``, a suite set's
    ``judge``); refused like a manifest's."""
    if not isinstance(partial, Mapping):
        raise JobError(f"a draw judge is an object, got {partial!r}")
    unknown = sorted(set(partial) - set(_JUDGE_FIELDS))
    if unknown:
        raise JobError(f"a draw judge takes {list(_JUDGE_FIELDS)}, not {unknown}")
    return _judge({"judge": {**DEFAULT_DRAW_JUDGE.to_contract(), **partial}})


def judge_field(partial: Mapping[str, Any]) -> dict[str, Any] | None:
    """A manifest's ``judge`` for these fields: the full block, or None when it is the defaults (never written,
    so the manifest hashes as one that never named it)."""
    judge = draw_judge_from(partial)
    return None if judge == DEFAULT_DRAW_JUDGE else judge.to_contract()


def _max_prompt_tokens(raw, sampling: Sampling) -> int | None:
    if "max_prompt_tokens" not in raw:
        return None
    value = _positive_int(raw, "max_prompt_tokens")
    limit = MAX_JOB_PROMPT_TOKENS
    if sampling.draw is not None and "episode" not in raw:
        limit = MAX_DRAWN_SEQUENCE_TOKENS - sampling.max_new_tokens
    if value > limit:
        raise JobError(f"max_prompt_tokens must be at most {limit} for this job, got {value}")
    return value


def _dtype(raw) -> str:
    if "dtype" not in raw:
        return DEFAULT_DTYPE
    value = raw["dtype"]
    if not isinstance(value, str) or value not in DTYPES:
        raise JobError(f"dtype must be one of {list(DTYPES)}, got {value!r}")
    return value


def _market(raw) -> dict | None:
    if "market" not in raw:
        return None
    value = raw["market"]
    # An agentic order names no prompt ids: its episodes start from their record 0.
    keys = {"adapter", "deadline_at"} if "episode" in raw else {"adapter", "deadline_at", "prompt_ids"}
    if not isinstance(value, Mapping) or set(value) != keys:
        raise JobError(f"market must name {', '.join(sorted(keys))}")
    adapter, deadline, ids = value["adapter"], value["deadline_at"], value.get("prompt_ids")
    if adapter is not None and not (
            isinstance(adapter, Mapping) and set(adapter) == {"sha256", "rank"}
            and isinstance(adapter["sha256"], str) and _SHA256_RE.match(adapter["sha256"])
            and type(adapter["rank"]) is int and adapter["rank"] > 0):
        raise JobError("market.adapter is null or {sha256, rank}")
    if type(deadline) not in (int, float) or not math.isfinite(deadline) or deadline <= 0:
        raise JobError("market.deadline_at must be a positive time")
    if "episode" not in raw and not (
            isinstance(ids, Mapping) and set(ids) == {"key", "sha256"} and isinstance(ids["key"], str)
            and ids["key"] and isinstance(ids["sha256"], str) and _SHA256_RE.match(ids["sha256"])):
        raise JobError("market.prompt_ids is {key, sha256}")
    return json.loads(json.dumps(value))


def job_dtype(job) -> str:
    """A job's compute dtype, on any job shape (a ``JobSpec``, a test's namespace, None): bfloat16 unless set."""
    value = getattr(job, "dtype", None)
    return value if value in DTYPES else DEFAULT_DTYPE


def _submit(raw) -> str | None:
    if "submit" not in raw:
        return None
    if raw["submit"] != SUBMIT_SCOPED:
        raise JobError(f"submit must be {SUBMIT_SCOPED!r} when present, got {raw['submit']!r}")
    return SUBMIT_SCOPED


@dataclass(frozen=True, slots=True)
class Sampling:
    """Imposed by the job, never chosen by the miner."""

    temperature: float
    top_p: float
    top_k: int
    min_new_tokens: int
    max_new_tokens: int
    n: int
    # Eval jobs only: the forced draw every sample follows (``corpus.eval_draw``); None = free sampling.
    draw: str | None = None
    # Draw jobs only (free-sampling miners do not apply it): tokens under min_p times the most likely are cut.
    min_p: float = 0.0


@dataclass(frozen=True, slots=True)
class Filter:
    """The grader that decides corpus membership. It never decides payment."""

    grader_id: str
    threshold: float


@dataclass(frozen=True, slots=True)
class EpisodeEnv:
    """The environment package an episode runs in, pinned by commit (SWE), or
    the registry environment it runs, pinned by its manifest sha256 (suite)."""

    package: str
    version: str
    split: str
    num_images: int | None
    # Suite only: the registry environment's name.
    name: str | None = None

    def to_contract(self) -> dict[str, Any]:
        if self.package == SUITE_PACKAGE:
            return {"package": self.package, "name": self.name, "version": self.version,
                    "split": self.split}
        return {"package": self.package, "version": self.version, "split": self.split,
                "num_images": self.num_images}


@dataclass(frozen=True, slots=True)
class SandboxBudgets:
    """The session budgets a token carries (raised to the task's declared limits)."""

    max_calls: int
    per_call_timeout_s: int
    cpu_s: int
    wall_s: int
    memory_bytes: int
    pids: int
    disk_bytes: int

    def to_contract(self) -> dict[str, int]:
        return {name: getattr(self, name) for name in SANDBOX_BUDGET_FIELDS}


@dataclass(frozen=True, slots=True)
class SandboxSpec:
    """What a signed-sandbox episode pins: the env name machines serve, the exact
    `env_package` record 0 must carry, the offered tools, the reliquary-sandbox
    commit and the session budgets."""

    env: str
    env_package: str
    tools: tuple[str, ...]
    sandbox_commit: str
    budgets: SandboxBudgets

    def to_contract(self) -> dict[str, Any]:
        return {"env": self.env, "env_package": self.env_package, "tools": list(self.tools),
                "sandbox_commit": self.sandbox_commit, "budgets": self.budgets.to_contract()}


@dataclass(frozen=True, slots=True)
class EpisodeSpec:
    """One agentic episode: the env, the harness and renderer that drive it,
    and its bounds. Only multi-turn jobs carry it."""

    env: EpisodeEnv
    harness: str
    renderer: str
    verifiers: str | None
    max_turns: int
    max_tokens_per_turn: int
    max_total_tokens: int
    # None for a suite episode: the validator replays every one itself.
    replay_fraction_failed: float | None
    execution: str = EXECUTION_REPLAY
    sandbox: SandboxSpec | None = None
    # {"id", "version", "digest"} of the reliquary-harness spec; None: the compatibility one.
    harness_spec: Mapping[str, str] | None = None
    # A bridged eval env's {"options", "image_lock_sha256"}; None for reliquary-swe and suites.
    bridge: Mapping[str, Any] | None = None
    # A customer version's {"env_id", "tasks_sha256", "image"} (package "customer"); None otherwise.
    customer: Mapping[str, str] | None = None
    # An `EPISODE_PROFILES` name; None: the default ceilings.
    profile: str | None = None
    # An eval episode that states its limits directly (no profile): a run cut by a model limit
    # scores 0, an infra end is redone, and the ceilings are the wire's (written only when True).
    limit_cut_fails: bool = False
    # openenv-step@2's action schema (the step tool's parameters); None otherwise.
    action_schema: Mapping[str, Any] | None = None
    # openenv-mcp@1's env tools ({name, description, inputSchema}, its tools/list); None otherwise.
    mcp_tools: tuple[Mapping[str, Any], ...] | None = None

    @property
    def is_suite(self) -> bool:
        return self.harness == SUITE_HARNESS

    @property
    def is_bridged(self) -> bool:
        """Its tasks come from a source other than reliquary-swe's (a bridged env, a customer version)."""
        return self.bridge is not None or self.customer is not None

    @property
    def is_customer(self) -> bool:
        return self.customer is not None

    def to_contract(self) -> dict[str, Any]:
        if self.is_suite:
            return {"env": self.env.to_contract(), "harness": self.harness,
                    "renderer": self.renderer, "max_turns": self.max_turns,
                    "max_tokens_per_turn": self.max_tokens_per_turn,
                    "max_total_tokens": self.max_total_tokens}
        contract = {"env": self.env.to_contract(), "harness": self.harness,
                    "renderer": self.renderer, "verifiers": self.verifiers,
                    "max_turns": self.max_turns, "max_tokens_per_turn": self.max_tokens_per_turn,
                    "max_total_tokens": self.max_total_tokens,
                    "replay_fraction_failed": self.replay_fraction_failed}
        if self.execution != EXECUTION_REPLAY:
            contract["execution"] = self.execution
            contract["sandbox"] = self.sandbox.to_contract()
        if self.harness_spec is not None:
            contract["harness_spec"] = dict(self.harness_spec)
        if self.bridge is not None:
            contract["bridge"] = {"options": dict(self.bridge["options"]),
                                  "image_lock_sha256": self.bridge["image_lock_sha256"]}
        if self.customer is not None:
            contract["customer"] = dict(self.customer)
        if self.profile is not None:
            contract["profile"] = self.profile
        if self.limit_cut_fails:
            contract["limit_cut_fails"] = True
        if self.action_schema is not None:
            contract["action_schema"] = json.loads(json.dumps(self.action_schema))
        if self.mcp_tools is not None:
            contract["mcp_tools"] = json.loads(json.dumps(list(self.mcp_tools)))
        return contract


@dataclass(frozen=True, slots=True)
class JobSpec:
    job_id: str
    checkpoint_repo: str
    checkpoint_revision: str
    checkpoint_sha256: str
    prompt_source: str
    prompt_count: int
    renderer_id: str
    eos_token_id: int
    sampling: Sampling
    slots_per_prompt: int
    filter: Filter | None
    prompt_order: str
    deadline_round: int | None
    # The job owns source rows [prompt_start, prompt_start + prompt_count), and
    # every prompt index it handles -- walk, submission, ledger, export -- is a
    # SOURCE index in that range.
    prompt_start: int = 0
    # Recorded for reproducibility (eval jobs); nothing verifies a miner used it.
    seed: int | None = None
    # "scoped" (order jobs only): miners submit on /corpus/jobs/{job_id}/submit.
    submit: str | None = None
    # Multi-turn agentic jobs only (spec §6); absent on every other job.
    episode: EpisodeSpec | None = None
    # A forced-draw job's judge thresholds; written only when they differ from the defaults.
    judge: DrawJudge = DEFAULT_DRAW_JUDGE
    # Its longest prompt, in tokens, when longer than a miner's default allowance (long context); None: the
    # default (``corpus_miner.PROMPT_ALLOWANCE_TOKENS``).
    max_prompt_tokens: int | None = None
    # The compute dtype of its miners and its audit (``DTYPES``); written only when not the default.
    dtype: str = DEFAULT_DTYPE
    # A base market order only: its adapter, delivery deadline and the artifact of its prompts as token ids.
    market: dict | None = None

    @property
    def prompt_end(self) -> int:
        """One past the last source row this job owns."""
        return self.prompt_start + self.prompt_count

    def owns(self, prompt_index: int) -> bool:
        return self.prompt_start <= prompt_index < self.prompt_end

    @property
    def total_slots(self) -> int:
        return self.prompt_count * self.slots_per_prompt

    @property
    def rejection_sampling(self) -> bool:
        """The flag: a job with a filter keeps only what the grader accepts."""
        return self.filter is not None

    def to_contract(self) -> dict[str, Any]:
        """A detached, JSON-native view, stable enough to hash and sign."""
        return {
            "schema": JOB_SCHEMA,
            "job_id": self.job_id,
            "checkpoint_repo": self.checkpoint_repo,
            "checkpoint_revision": self.checkpoint_revision,
            "checkpoint_sha256": self.checkpoint_sha256,
            "prompt_source": self.prompt_source,
            "prompt_count": self.prompt_count,
            "renderer_id": self.renderer_id,
            "eos_token_id": self.eos_token_id,
            "sampling": {
                "temperature": self.sampling.temperature,
                "top_p": self.sampling.top_p,
                "top_k": self.sampling.top_k,
                "min_new_tokens": self.sampling.min_new_tokens,
                "max_new_tokens": self.sampling.max_new_tokens,
                "n": self.sampling.n,
                # Written only when set: every free-sampling manifest hashes as before.
                **({"draw": self.sampling.draw} if self.sampling.draw is not None else {}),
                **({"min_p": self.sampling.min_p} if self.sampling.min_p else {}),
            },
            "slots_per_prompt": self.slots_per_prompt,
            "filter": (
                None
                if self.filter is None
                else {
                    "grader_id": self.filter.grader_id,
                    "threshold": self.filter.threshold,
                }
            ),
            "prompt_order": self.prompt_order,
            "deadline_round": self.deadline_round,
            **({"prompt_start": self.prompt_start} if self.prompt_start else {}),
            **({"seed": self.seed} if self.seed is not None else {}),
            **({"submit": self.submit} if self.submit is not None else {}),
            **({"judge": self.judge.to_contract()} if self.judge != DEFAULT_DRAW_JUDGE else {}),
            **({"max_prompt_tokens": self.max_prompt_tokens} if self.max_prompt_tokens is not None else {}),
            **({"dtype": self.dtype} if self.dtype != DEFAULT_DTYPE else {}),
            **({"market": json.loads(json.dumps(self.market))} if self.market is not None else {}),
            **({"episode": self.episode.to_contract()} if self.episode is not None else {}),
        }


def _text(raw: Mapping[str, Any], field: str) -> str:
    value = raw.get(field)
    if not isinstance(value, str) or not value or value.strip() != value:
        raise JobError(f"{field} must be non-empty trimmed text, got {value!r}")
    return value


def _positive_int(raw: Mapping[str, Any], field: str) -> int:
    value = raw.get(field)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise JobError(f"{field} must be a positive whole number, got {value!r}")
    return value


def _non_negative_int(raw: Mapping[str, Any], field: str) -> int:
    value = raw.get(field)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise JobError(f"{field} must be a non-negative whole number, got {value!r}")
    return value


def _number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise JobError(f"{field} must be a number, got {value!r}")
    return float(value)


def _parse_sampling(raw: Any) -> Sampling:
    if not isinstance(raw, Mapping):
        raise JobError("sampling must be an object")
    unknown = set(raw) - set(_SAMPLING_FIELDS) - {"draw", "min_p"}
    if unknown:
        raise JobError(f"sampling has unknown fields: {sorted(unknown)}")
    missing = [f for f in _SAMPLING_FIELDS if f not in raw]
    if missing:
        raise JobError(f"sampling is missing: {', '.join(missing)}")
    temperature = _number(raw["temperature"], "sampling.temperature")
    if temperature <= 0:
        raise JobError(f"sampling.temperature must be positive, got {temperature}")
    top_p = _number(raw["top_p"], "sampling.top_p")
    if not 0.0 < top_p <= 1.0:
        raise JobError(f"sampling.top_p must be in (0, 1], got {top_p}")
    top_k = raw["top_k"]
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0:
        raise JobError(f"sampling.top_k must be a non-negative whole number, got {top_k!r}")
    max_new_tokens = _positive_int(raw, "max_new_tokens")
    if max_new_tokens > MAX_COMPLETION_TOKENS:
        raise JobError(
            f"sampling.max_new_tokens {max_new_tokens} is above the wire's "
            f"{MAX_COMPLETION_TOKENS}, so a completion at this job's cap could "
            "never be submitted"
        )
    min_new_tokens = _positive_int(raw, "min_new_tokens")
    if min_new_tokens < MIN_NEW_TOKENS_FLOOR:
        raise JobError(
            f"sampling.min_new_tokens must be at least {MIN_NEW_TOKENS_FLOOR}, "
            f"got {min_new_tokens}: the terminator counts toward the budget, so "
            "a lower floor pays a slot for a completion with no text in it"
        )
    if min_new_tokens > max_new_tokens:
        raise JobError(
            f"sampling.min_new_tokens {min_new_tokens} exceeds max_new_tokens {max_new_tokens}"
        )
    n = _positive_int(raw, "n")
    if n > MAX_COMPLETIONS_PER_SUBMISSION:
        raise JobError(
            f"sampling.n {n} is above the wire's "
            f"{MAX_COMPLETIONS_PER_SUBMISSION} completions per submission, so "
            "every submission this job asks for would be refused unparsed"
        )
    from reliquary.corpus.eval_draw import parse_draw

    try:
        draw = parse_draw(raw)
    except ValueError as exc:
        raise JobError(str(exc)) from None
    min_p = _number(raw["min_p"], "sampling.min_p") if "min_p" in raw else 0.0
    if not 0.0 <= min_p < 1.0:
        raise JobError(f"sampling.min_p must be in [0, 1), got {min_p}")
    if min_p and draw is None:
        raise JobError("sampling.min_p is for draw jobs: a free-sampling miner does not apply it")
    return Sampling(
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        min_new_tokens=min_new_tokens,
        max_new_tokens=max_new_tokens,
        n=n,
        draw=draw,
        min_p=min_p,
    )


def _parse_filter(raw: Any) -> Filter | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise JobError("filter must be an object or null")
    unknown = set(raw) - set(_FILTER_FIELDS)
    if unknown:
        raise JobError(f"filter has unknown fields: {sorted(unknown)}")
    missing = [f for f in _FILTER_FIELDS if f not in raw]
    if missing:
        raise JobError(f"filter is missing: {', '.join(missing)}")
    return Filter(
        grader_id=_text(raw, "grader_id"),
        threshold=_number(raw["threshold"], "filter.threshold"),
    )


def _fields(raw: Any, allowed: tuple[str, ...], label: str,
            optional: tuple[str, ...] = ()) -> Mapping[str, Any]:
    if not isinstance(raw, Mapping):
        raise JobError(f"{label} must be an object")
    unknown = set(raw) - set(allowed) - set(optional)
    if unknown:
        raise JobError(f"{label} has unknown fields: {sorted(unknown)}")
    missing = [f for f in allowed if f not in raw]
    if missing:
        raise JobError(f"{label} is missing: {', '.join(missing)}")
    return raw


def _bounded_int(raw: Mapping[str, Any], field: str, low: int, high: int, label: str) -> int:
    value = raw[field]
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise JobError(f"{label}.{field} must be a whole number in [{low}, {high}], got {value!r}")
    return value


def _parse_sandbox(raw: Any, package: str, cpu_ceiling: int | None = None) -> SandboxSpec:
    raw = _fields(raw, _SANDBOX_FIELDS, "episode.sandbox")
    if raw["env"] != package:
        raise JobError(f"episode.sandbox.env must be the episode's package {package!r}")
    env_package = raw["env_package"]
    if package == CUSTOMER_PACKAGE:
        if not isinstance(env_package, str) or not _CUSTOMER_ENV_PACKAGE_RE.match(env_package):
            raise JobError("episode.sandbox.env_package must read '<distribution>==<version>+g<16 hex>', "
                           "the customer entry's env_package record 0 carries")
    elif (not isinstance(env_package, str) or not env_package.startswith(f"{package}==")
            or not _ENV_PACKAGE_SUFFIX_RE.match(env_package[len(package) + 2:])):
        raise JobError("episode.sandbox.env_package must read "
                       "'<package>==<version>+g<16 hex>.vfb<bridge version>', "
                       "the env_package record 0 carries")
    tools = raw["tools"]
    if tools not in _SANDBOX_TOOL_SETS:
        raise JobError("episode.sandbox.tools must be ['bash'], ['bash', 'edit'], ['step'] or ['functions']")
    if tools == ["step"] and package != CUSTOMER_PACKAGE:
        raise JobError("episode.sandbox.tools ['step'] is an env server's: a customer version's only")
    commit = raw["sandbox_commit"]
    if not isinstance(commit, str) or not _COMMIT_RE.match(commit):
        raise JobError("episode.sandbox.sandbox_commit must be a 40-hex commit")
    budgets_raw = _fields(raw["budgets"], SANDBOX_BUDGET_FIELDS, "episode.sandbox.budgets")
    # An eval episode that scores limit cuts (a profile, or `limit_cut_fails`) may raise its CPU
    # budget to its wall budget (the gateways raise EPISODE_MAX_CPU_S to match): CPU time is an
    # infra limit, the wall must cut first.
    bounds = {**_SANDBOX_BUDGET_BOUNDS, **({"cpu_s": cpu_ceiling} if cpu_ceiling else {})}
    budgets = SandboxBudgets(**{
        name: _bounded_int(budgets_raw, name, 1, bounds[name],
                           "episode.sandbox.budgets")
        for name in SANDBOX_BUDGET_FIELDS})
    return SandboxSpec(env=raw["env"], env_package=env_package, tools=tuple(tools),
                       sandbox_commit=commit, budgets=budgets)


def _parse_suite_episode(raw: Mapping[str, Any], eval_job: bool) -> EpisodeSpec:
    """A suite episode: which registry environment, at which manifest, and the
    renderer it declares. That the registry has it, at that manifest and with
    that renderer, is checked where the job is resolved
    (`reliquary.corpus.suite_episode.suite_spec_refusal`): this layer is pure."""
    raw = _fields(raw, _SUITE_EPISODE_FIELDS, "episode")
    env = _fields(raw["env"], _SUITE_ENV_FIELDS, "episode.env")
    if env["package"] != SUITE_PACKAGE:
        raise JobError(f"a suite episode's episode.env.package must be {SUITE_PACKAGE!r}")
    if not isinstance(env["name"], str) or not _ENV_NAME_RE.match(env["name"]):
        raise JobError(f"episode.env.name must be a registry environment name, got {env['name']!r}")
    if not isinstance(env["version"], str) or not _SHA256_RE.match(env["version"]):
        raise JobError("episode.env.version must be the environment's 64-hex manifest sha256")
    _check_split(env["split"], eval_job)
    renderer = raw["renderer"]
    if not isinstance(renderer, str) or not renderer or renderer.strip() != renderer:
        raise JobError(f"episode.renderer must be the environment's renderer id, got {renderer!r}")
    max_total = _bounded_int(raw, "max_total_tokens", 1, MAX_EPISODE_TOTAL_TOKENS, "episode")
    return EpisodeSpec(
        env=EpisodeEnv(package=env["package"], version=env["version"], split=env["split"],
                       num_images=None, name=env["name"]),
        harness=SUITE_HARNESS, renderer=renderer, verifiers=None,
        max_turns=_bounded_int(raw, "max_turns", 1, MAX_EPISODE_TURNS, "episode"),
        max_tokens_per_turn=_bounded_int(raw, "max_tokens_per_turn", 1,
                                         min(max_total, MAX_SUITE_TOKENS_PER_TURN), "episode"),
        max_total_tokens=max_total,
        replay_fraction_failed=None,
    )


def _parse_episode(raw: Any, eval_job: bool = False) -> EpisodeSpec:
    if isinstance(raw, Mapping) and raw.get("harness") == SUITE_HARNESS:
        return _parse_suite_episode(raw, eval_job)
    raw = _fields(raw, _EPISODE_FIELDS, "episode", optional=_EPISODE_OPTIONAL_FIELDS)
    env = _fields(raw["env"], _EPISODE_ENV_FIELDS, "episode.env")
    if not isinstance(env["package"], str) or env["package"] not in EPISODE_ENV_PACKAGES:
        raise JobError(f"episode.env.package must be one of {sorted(EPISODE_ENV_PACKAGES)}")
    customer_episode = env["package"] == CUSTOMER_PACKAGE
    if customer_episode:
        if not isinstance(env["version"], str) or not _SHA256_RE.match(env["version"]):
            raise JobError("episode.env.version of a customer version is the sha256 of its tasks")
    elif not isinstance(env["version"], str) or not _COMMIT_RE.match(env["version"]):
        raise JobError("episode.env.version must be the environment repository's 40-hex commit")
    _check_split(env["split"], eval_job)
    if raw["harness"] not in EPISODE_HARNESSES:
        raise JobError(f"episode.harness must be one of {sorted(EPISODE_HARNESSES)}")
    if env["package"] not in _HARNESS_PACKAGES[raw["harness"]]:
        raise JobError(f"the {raw['harness']!r} harness runs "
                       f"{sorted(_HARNESS_PACKAGES[raw['harness']])}, not {env['package']!r}")
    if not isinstance(raw["renderer"], str) or not _RENDERER_RE.match(raw["renderer"]):
        raise JobError(f"episode.renderer must read renderers:<name>@<version>, got {raw['renderer']!r}")
    if not isinstance(raw["verifiers"], str) or not _COMMIT_RE.match(raw["verifiers"]):
        raise JobError("episode.verifiers must be a 40-hex commit")
    profile = _episode_profile(raw, env["package"], eval_job)
    direct = _direct_limits(raw, profile, eval_job)
    if profile is not None:
        turns_ceiling, tokens_ceiling = profile.max_turns, profile.max_total_tokens
    elif direct:
        turns_ceiling, tokens_ceiling = EPISODE_TURNS_CEILING, EPISODE_TOKENS_CEILING
    else:
        turns_ceiling, tokens_ceiling = MAX_EPISODE_TURNS, MAX_EPISODE_TOTAL_TOKENS
    max_total = _bounded_int(raw, "max_total_tokens", 1, tokens_ceiling, "episode")
    fraction = raw["replay_fraction_failed"]
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)) or not 0.0 <= fraction <= 1.0:
        raise JobError(f"episode.replay_fraction_failed must be in [0, 1], got {fraction!r}")
    if "execution" in raw and raw["execution"] == EXECUTION_REPLAY:
        raise JobError("episode.execution is written only when it is not 'replay'")
    execution = raw.get("execution", EXECUTION_REPLAY)
    if not isinstance(execution, str) or execution not in EXECUTIONS:
        raise JobError(f"episode.execution must be one of {sorted(EXECUTIONS)}, got {execution!r}")
    sandbox = None
    if execution == EXECUTION_SIGNED_SANDBOX:
        if "sandbox" not in raw:
            raise JobError("a signed_sandbox episode needs episode.sandbox")
        sandbox = _parse_sandbox(raw["sandbox"], env["package"],
                                 profile.min_wall_s if profile else
                                 _SANDBOX_BUDGET_BOUNDS["wall_s"] if direct else None)
    elif "sandbox" in raw:
        raise JobError("episode.sandbox is only for execution 'signed_sandbox'")
    harness_spec = None
    if "harness_spec" in raw:
        harness_spec = _parse_harness_spec(raw["harness_spec"], "episode.harness_spec")
    bridge = None
    if env["package"] in BRIDGED_EVAL_PACKAGES:
        if not eval_job or execution != EXECUTION_SIGNED_SANDBOX:
            raise JobError(f"{env['package']!r} runs only in an eval job on the signed sandbox")
        if "bridge" not in raw:
            raise JobError(f"an episode on {env['package']!r} needs episode.bridge")
        bridge = _parse_bridge(raw["bridge"])
    elif "bridge" in raw:
        raise JobError(f"episode.bridge is only for {sorted(BRIDGED_EVAL_PACKAGES)}")
    if sandbox is not None and (tuple(sandbox.tools) == STEP_TOOLS) != (
            harness_spec is not None and harness_spec.get("id") in STEP_HARNESSES + MCP_HARNESSES):
        raise JobError(f"an episode offering step is played by harness {STEP_HARNESS} or openenv-mcp (or their vision "
                       "variants), and only such an episode")
    if (sandbox is not None and tuple(sandbox.tools) == FUNCTIONS_TOOLS
            and (harness_spec is None or harness_spec["id"] != NATIVE_HARNESS)):
        raise JobError(f"an episode offering functions is played by a {NATIVE_HARNESS} harness (episode.harness_spec)")
    action_schema = _parse_action_schema(raw, harness_spec)
    mcp_tools = _parse_mcp_tools(raw, harness_spec)
    customer = None
    if customer_episode:
        if not eval_job or execution != EXECUTION_SIGNED_SANDBOX:
            raise JobError("a customer version runs only in an eval job on the signed sandbox")
        if "customer" not in raw:
            raise JobError("an episode on a customer version needs episode.customer")
        customer = _parse_customer(raw["customer"], env["split"], env["version"])
    elif "customer" in raw:
        raise JobError(f"episode.customer is only for package {CUSTOMER_PACKAGE!r}")
    episode = EpisodeSpec(
        env=EpisodeEnv(package=env["package"], version=env["version"], split=env["split"],
                       num_images=_bounded_int(env, "num_images", 1, 1000, "episode.env")),
        harness=raw["harness"], renderer=raw["renderer"], verifiers=raw["verifiers"],
        max_turns=_bounded_int(raw, "max_turns", 1, turns_ceiling, "episode"),
        max_tokens_per_turn=_bounded_int(raw, "max_tokens_per_turn", 1, max_total, "episode"),
        max_total_tokens=max_total,
        replay_fraction_failed=float(fraction),
        execution=execution, sandbox=sandbox, harness_spec=harness_spec, bridge=bridge, customer=customer,
        profile=raw.get("profile"), limit_cut_fails=direct, action_schema=action_schema,
        mcp_tools=mcp_tools,
    )
    if profile is not None:
        _check_profile(episode, profile)
    elif direct:
        _check_limit_budgets(episode, "episode.limit_cut_fails")
    return episode


def _direct_limits(raw: Mapping[str, Any], profile: EpisodeProfile | None, eval_job: bool) -> bool:
    """`episode.limit_cut_fails`: an eval episode that states its limits itself (turns, context,
    the sandbox's call, CPU and wall budgets) and is scored as a profile is: a run a model limit
    cut scores 0, an infra end is redone. Written only as true; a profile already implies it."""
    if "limit_cut_fails" not in raw:
        return False
    if raw["limit_cut_fails"] is not True:
        raise JobError("episode.limit_cut_fails is written only as true")
    if profile is not None:
        raise JobError("episode.profile already scores limit cuts as failures: "
                       "drop episode.limit_cut_fails")
    if not eval_job:
        raise JobError("episode.limit_cut_fails is for eval jobs only")
    return True


def _episode_profile(raw: Mapping[str, Any], package: str, eval_job: bool) -> EpisodeProfile | None:
    if "profile" not in raw:
        return None
    name = raw["profile"]
    if not isinstance(name, str) or name not in EPISODE_PROFILES:
        raise JobError(f"episode.profile must be one of {sorted(EPISODE_PROFILES)}, got {name!r}")
    profile = EPISODE_PROFILES[name]
    if not eval_job:
        raise JobError(f"episode.profile {name!r} is for eval jobs only")
    if package != profile.package:
        raise JobError(f"episode.profile {name!r} runs {profile.package!r}, not {package!r}")
    return profile


def _check_profile(episode: EpisodeSpec, profile: EpisodeProfile) -> None:
    """What a profile pins besides its ceilings: the harness, the signed sandbox and the
    per-command timeout."""
    pin = episode.harness_spec
    if pin is None or (pin["id"], pin["version"]) != profile.harness:
        raise JobError(f"episode.profile {episode.profile!r} plays harness "
                       f"{'@'.join(profile.harness)}: episode.harness_spec must name it")
    if episode.execution != EXECUTION_SIGNED_SANDBOX:
        raise JobError(f"episode.profile {episode.profile!r} runs on the signed sandbox")
    budgets = episode.sandbox.budgets
    if budgets.per_call_timeout_s != profile.per_call_timeout_s:
        raise JobError(f"episode.profile {episode.profile!r} times each command out at "
                       f"{profile.per_call_timeout_s} s: episode.sandbox.budgets.per_call_timeout_s "
                       f"must be {profile.per_call_timeout_s}")
    if budgets.max_calls < profile.max_turns:
        raise JobError(f"episode.profile {episode.profile!r}: the call budget never cuts before its "
                       f"{profile.max_turns}-step cap (episode.sandbox.budgets.max_calls >= "
                       f"{profile.max_turns})")
    if budgets.wall_s < profile.min_wall_s:
        raise JobError(f"episode.profile {episode.profile!r}: episode.sandbox.budgets.wall_s must be "
                       f"at least {profile.min_wall_s}")
    _check_limit_budgets(episode, f"episode.profile {episode.profile!r}")


def _check_limit_budgets(episode: EpisodeSpec, label: str) -> None:
    """An episode that scores limit cuts runs on the signed sandbox, its call budget never cuts
    before its turn cap (a model that makes one call per turn), and its wall budget, an infra
    limit, cuts before its CPU budget."""
    if episode.execution != EXECUTION_SIGNED_SANDBOX:
        raise JobError(f"{label} runs on the signed sandbox")
    budgets = episode.sandbox.budgets
    if budgets.max_calls < episode.max_turns:
        raise JobError(f"{label}: the call budget never cuts before the {episode.max_turns}-turn cap "
                       f"(episode.sandbox.budgets.max_calls >= {episode.max_turns})")
    if budgets.cpu_s < budgets.wall_s:
        raise JobError(f"{label}: episode.sandbox.budgets.cpu_s must be at "
                       f"least wall_s ({budgets.wall_s}), so the wall budget cuts first")


def _parse_bridge(raw: Any) -> dict[str, Any]:
    raw = _fields(raw, _BRIDGE_FIELDS, "episode.bridge")
    options = raw["options"]
    if not isinstance(options, Mapping) or not options:
        raise JobError("episode.bridge.options must be the gateway's options for the env")
    try:
        json.dumps(options, allow_nan=False)
    except (TypeError, ValueError):
        raise JobError("episode.bridge.options must be plain JSON") from None
    lock = raw["image_lock_sha256"]
    if not isinstance(lock, str) or not _SHA256_RE.match(lock):
        raise JobError("episode.bridge.image_lock_sha256 must be a 64-hex sha256")
    return {"options": dict(options), "image_lock_sha256": lock}


def _parse_action_schema(raw: Mapping[str, Any], harness_spec: Mapping[str, str] | None) -> dict[str, Any] | None:
    """`episode.action_schema`: required by openenv-step@2 (and its vision variant), refused anywhere else."""
    wants = (harness_spec is not None and harness_spec.get("id") in STEP_HARNESSES
             and harness_spec.get("version") == ACTION_SCHEMA_HARNESS_VERSION)
    if not wants:
        if "action_schema" in raw:
            raise JobError("episode.action_schema is only for a step episode of openenv-step@2")
        return None
    schema = raw.get("action_schema")
    if not isinstance(schema, Mapping) or schema.get("type") != "object":
        raise JobError("an openenv-step@2 episode needs episode.action_schema, a JSON schema of type object")
    try:
        size = len(json.dumps(schema, sort_keys=True).encode())
    except (TypeError, ValueError):
        raise JobError("episode.action_schema must be JSON") from None
    if size > MAX_ACTION_SCHEMA_BYTES:
        raise JobError(f"episode.action_schema is {size} bytes, at most {MAX_ACTION_SCHEMA_BYTES}")
    return json.loads(json.dumps(schema))


def _parse_mcp_tools(raw: Mapping[str, Any], harness_spec: Mapping[str, str] | None) -> tuple[dict, ...] | None:
    """`episode.mcp_tools`: required by openenv-mcp@1 (and its vision variant), refused anywhere else."""
    if harness_spec is None or harness_spec.get("id") not in MCP_HARNESSES:
        if "mcp_tools" in raw:
            raise JobError("episode.mcp_tools is only for an episode of openenv-mcp@1")
        return None
    tools = raw.get("mcp_tools")
    names = set()
    if not isinstance(tools, list) or not 0 < len(tools) <= MAX_MCP_TOOLS:
        raise JobError(f"an openenv-mcp episode needs episode.mcp_tools, 1 to {MAX_MCP_TOOLS} tools")
    for tool in tools:
        if (not isinstance(tool, Mapping) or not isinstance(tool.get("name"), str) or tool["name"] in names
                or not isinstance(tool.get("inputSchema"), Mapping) or tool["inputSchema"].get("type") != "object"
                or set(tool) - {"name", "description", "inputSchema"}):
            raise JobError("episode.mcp_tools are {name, description, inputSchema} with distinct names and object "
                           "schemas")
        names.add(tool["name"])
    try:
        size = len(json.dumps(tools, sort_keys=True).encode())
    except (TypeError, ValueError):
        raise JobError("episode.mcp_tools must be JSON") from None
    if size > MAX_MCP_TOOLS_BYTES:
        raise JobError(f"episode.mcp_tools is {size} bytes, at most {MAX_MCP_TOOLS_BYTES}")
    return tuple(json.loads(json.dumps(tools)))


def _parse_customer(raw: Any, split: Any, version: Any) -> dict[str, str]:
    """`episode.customer`: the version, its tasks' sha256 (`episode.env.version`) and its image; the split is the
    version as the gateway names it."""
    from reliquary.customer_env import parse_env_id

    raw = _fields(raw, _CUSTOMER_FIELDS, "episode.customer")
    try:
        env = parse_env_id(raw["env_id"])
    except ValueError as exc:
        raise JobError(f"episode.customer.env_id: {exc}") from None
    if split != f"{env.account}/{env.name}@{env.sha256}":
        raise JobError("episode.env.split of a customer version is <account>/<name>@<sha256> of its env_id")
    if raw["tasks_sha256"] != version:
        raise JobError("episode.customer.tasks_sha256 must be episode.env.version")
    image = raw["image"]
    # None: a Harbor version, whose tasks each name their own image (pinned in its frozen tasks).
    if image is not None and (not isinstance(image, str) or not image.startswith("registry.reliqua.ai/customer-envs/")
                              or not re.fullmatch(r"[^@\s]+@sha256:[0-9a-f]{64}", image)):
        raise JobError("episode.customer.image must be the version's image in our customer registry, or null")
    return {name: raw[name] for name in _CUSTOMER_FIELDS}


def parse_harness_spec(raw: Any, where: str) -> dict[str, str]:
    """`{id, version, digest}` of a reliquary-harness spec, by shape (ValueError otherwise):
    whether this binary serves it is `agentic_swe.harness_pin_refusal`'s."""
    if not isinstance(raw, Mapping) or set(raw) != set(_HARNESS_SPEC_FIELDS):
        raise ValueError(f"{where} must be {{id, version, digest}}")
    for name in ("id", "version"):
        if not isinstance(raw[name], str) or not _HARNESS_NAME_RE.match(raw[name]):
            raise ValueError(f"{where}.{name} must be a harness name (lowercase, digits, '.' and '-')")
    if not isinstance(raw["digest"], str) or not _SHA256_RE.match(raw["digest"]):
        raise ValueError(f"{where}.digest must be a 64-hex sha256")
    return {name: raw[name] for name in _HARNESS_SPEC_FIELDS}


def _parse_harness_spec(raw: Any, where: str) -> dict[str, str]:
    try:
        return parse_harness_spec(raw, where)
    except ValueError as exc:
        raise JobError(str(exc)) from None


def _check_episode_job(job: JobSpec) -> None:
    """The rules that bind the rest of a manifest once it carries `episode`."""
    episode = job.episode
    if job.sampling.n != 1:
        raise JobError("an episode job submits one trajectory per slot: sampling.n must be 1")
    if job.slots_per_prompt < 2:
        raise JobError("an episode job needs slots_per_prompt >= 2 (spec §6)")
    if job.filter is not None:
        raise JobError("an episode job is graded by its grade executors (a suite one by its "
                       "replay), not by a filter")
    if job.prompt_order != PROMPT_ORDER_FREE:
        raise JobError("an episode job runs episodes concurrently: prompt_order must be 'free'")
    if job.sampling.max_new_tokens != episode.max_tokens_per_turn:
        raise JobError("sampling.max_new_tokens must equal episode.max_tokens_per_turn")
    if job.renderer_id != episode.renderer:
        raise JobError("renderer_id must equal episode.renderer")
    if episode.execution == EXECUTION_SIGNED_SANDBOX:
        if episode.replay_fraction_failed != 0.0:
            raise JobError("a signed_sandbox episode is never replayed: "
                           "replay_fraction_failed must be 0")
        if episode.sandbox.budgets.max_calls < episode.max_turns:
            raise JobError("episode.sandbox.budgets.max_calls must be at least episode.max_turns")
        if is_eval_source(job.prompt_source) and episode.env.split == "train":
            # A release that predates evals checks a signed job's split, not its
            # prompt_source: on `train` it would mine the identity rows, the wrong tasks.
            raise JobError("an eval job on the signed sandbox names its set's split, never "
                           "'train', so a release that predates evals refuses it")
        if episode.env.split == "train" and episode.env.num_images != BRIDGED_SWESMITH_IMAGES:
            raise JobError(f"a signed_sandbox job serves SWE-smith at the "
                           f"{BRIDGED_SWESMITH_IMAGES} images the bridge serves: "
                           f"episode.env.num_images must be {BRIDGED_SWESMITH_IMAGES}")
    elif not episode.is_suite and is_eval_source(job.prompt_source):
        # A replayed SWE episode trusts the miner's box: an eval of it would be
        # graded on what the miner says its tests did.
        raise JobError("an eval job on SWE runs in the signed sandbox")
    if (episode.is_suite and job.prompt_source != episode.env.name
            and not is_eval_source(job.prompt_source)):
        raise JobError("a suite episode job draws its prompts from its environment "
                       f"or an eval set: prompt_source must be {episode.env.name!r} "
                       "or an eval source")
    _check_catalog_split(episode.env.split, is_eval_source(job.prompt_source),
                         episode.env.name if episode.is_suite else episode.env.package)


def episode_contract(raw: Any, *, eval_job: bool) -> dict[str, Any]:
    """An `episode` object as a manifest carries it once parsed (JobError otherwise)."""
    return _parse_episode(raw, eval_job).to_contract()


def parse_job(raw: Mapping[str, Any]) -> JobSpec:
    """Read one manifest, or refuse it naming exactly what is wrong."""
    if not isinstance(raw, Mapping):
        raise JobError("a job manifest must be an object")
    unknown = set(raw) - set(_JOB_FIELDS) - set(_OPTIONAL_JOB_FIELDS)
    if unknown:
        raise JobError(f"unknown job fields: {sorted(unknown)}")
    missing = [f for f in _JOB_FIELDS if f not in raw]
    if missing:
        raise JobError(f"job is missing: {', '.join(missing)}")
    if raw["schema"] != JOB_SCHEMA:
        raise JobError(f"unsupported job schema {raw['schema']!r}")

    job_id = _text(raw, "job_id")
    if not JOB_ID_RE.match(job_id):
        raise JobError(f"unusable job id {job_id!r}")

    checkpoint_sha256 = _text(raw, "checkpoint_sha256")
    if not _SHA256_RE.match(checkpoint_sha256):
        raise JobError("checkpoint_sha256 must be 64 lowercase hex characters")

    prompt_order = _text(raw, "prompt_order")
    if prompt_order not in PROMPT_ORDERS:
        raise JobError(f"unknown prompt order {prompt_order!r}")

    deadline_round = raw["deadline_round"]
    if deadline_round is not None and (
        isinstance(deadline_round, bool)
        or not isinstance(deadline_round, int)
        or deadline_round < 0
    ):
        raise JobError(f"deadline_round must be a non-negative round or null, got {deadline_round!r}")

    prompt_source = _text(raw, "prompt_source")
    sampling = _parse_sampling(raw["sampling"])
    job = JobSpec(
        job_id=job_id,
        checkpoint_repo=_text(raw, "checkpoint_repo"),
        checkpoint_revision=_text(raw, "checkpoint_revision"),
        checkpoint_sha256=checkpoint_sha256,
        prompt_source=prompt_source,
        prompt_count=_positive_int(raw, "prompt_count"),
        renderer_id=_text(raw, "renderer_id"),
        eos_token_id=_non_negative_int(raw, "eos_token_id"),
        sampling=sampling,
        slots_per_prompt=_positive_int(raw, "slots_per_prompt"),
        filter=_parse_filter(raw["filter"]),
        prompt_order=prompt_order,
        deadline_round=deadline_round,
        prompt_start=(
            _non_negative_int(raw, "prompt_start") if "prompt_start" in raw else 0
        ),
        seed=_non_negative_int(raw, "seed") if "seed" in raw else None,
        submit=_submit(raw),
        max_prompt_tokens=_max_prompt_tokens(raw, sampling),
        dtype=_dtype(raw),
        market=_market(raw),
        judge=_judge(raw),
        episode=(_parse_episode(raw["episode"], is_eval_source(prompt_source))
                 if "episode" in raw else None),
    )
    if job.episode is not None:
        _check_episode_job(job)
    if job.sampling.draw is not None:
        _check_draw_job(job)
    elif "judge" in raw:
        raise JobError("judge sets a forced draw's thresholds: a job without sampling.draw has none to judge")
    elif job.dtype != DEFAULT_DTYPE:
        raise JobError(f"dtype {job.dtype} is for forced draw jobs: a proof's thresholds are bfloat16's")
    return job


def _check_draw_job(job: JobSpec) -> None:
    """A forced draw, on any job (eval or generation, single-turn or episode, suite included): keyed on its seed,
    its samples in free order, a failed slot reopened with its own draw (``corpus.eval_draw``)."""
    if job.seed is None:
        raise JobError("sampling.draw keys the draw on the job's seed: a seed is required")
    if job.prompt_order == PROMPT_ORDER_MINER_WALK:
        raise JobError("sampling.draw takes the draw slot from the cursor: a miner_walk job walks it")
    if job.sampling.top_k == 1:
        # Greedy: the audit scores a miss on its raw logit gap (``forced_sampling._greedy``), so only one
        # temperature means it, and the runner-up must stay possible (an honest near-tie flip).
        if job.sampling.temperature != 1.0:
            raise JobError(f"a greedy draw (top_k 1) runs at temperature 1, got {job.sampling.temperature}")
        if job.judge is not None and job.judge.edge_margin <= 0:
            raise JobError("a greedy draw (top_k 1) needs judge.edge_margin above 0: an honest flip to the "
                           "runner-up would be impossible")


def is_signed_sandbox(job: JobSpec) -> bool:
    return job.episode is not None and job.episode.execution == EXECUTION_SIGNED_SANDBOX


BRIDGED_SWESMITH_IMAGES = 20
"""SWE-smith's image count in the split a gateway serves through the verifiers bridge
(reliquary-swe's default)."""


