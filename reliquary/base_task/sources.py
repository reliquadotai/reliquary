"""The base task's prompt sources (design §5): prompts only, our teacher writes the answers.

Every HF repo id, config and split below is UNVERIFIED: taken from the source review
(2026-11-29), never fetched by tests. ``row_to_prompt`` follows each dataset card's
documented row schema; where that schema is not known, it raises NotImplementedError,
so a real build stops at that source instead of guessing.

``weight`` is the source's share of its domain (the domains of one table sum to 1);
the domain shares are ``DOMAIN_WEIGHTS``. Within-domain values are the builder's
choice (design §13), from the approximate unique-prompt counts of the review.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

Reference = dict | None
RowToPrompt = Callable[[Mapping], "tuple[str, Reference] | None"]

DOMAIN_WEIGHTS: dict[str, float] = {
    "chat": 0.30,
    "math": 0.25,
    "multilingual": 0.13,
    "code": 0.12,
    "science": 0.10,
    "instruction_following": 0.06,
    "tools": 0.04,
}


@dataclass(frozen=True)
class StockSource:
    name: str
    hf_repo: str
    split: str
    domain: str
    licence: str
    verifiable: bool
    weight: float
    row_to_prompt: RowToPrompt
    config: str | None = None
    pii_filter: bool = False  # WildChat: drop rows with emails, phones, secrets


# Excluded by name (design §5): non-commercial, research-only or no redistribution.
EXCLUDED: dict[str, str] = {
    "megascience": "CC-BY-NC-SA",
    "scp-116k": "CC-BY-NC-SA",
    "apigen-mt": "CC-BY-NC",
    "xlam": "research purposes only",
    "lmsys-chat-1m": "no redistribution, and miners see prompts",
    "tulu-3": "non-commercial subsets (No Robots...)",
}
_NON_COMMERCIAL = re.compile(r"(?:^|[-_ ])nc(?:$|[-_ ])|non-?commercial|research", re.I)
_NEMOTRON_V1 = "nvidia/Nemotron-Post-Training-Dataset-v1"


def exclusion_of(source: StockSource) -> str | None:
    """Why ``source`` may not be used, or None."""
    names = f"{source.name} {source.hf_repo}".casefold()
    for key, reason in EXCLUDED.items():
        if key in names:
            return f"{source.name!r} is excluded: {reason}"
    if source.hf_repo == _NEMOTRON_V1 and source.split == "chat":
        return f"{source.name!r} is excluded: Nemotron v1 chat is lmsys-derived"
    if _NON_COMMERCIAL.search(source.licence):
        return f"{source.name!r} has a non-commercial licence ({source.licence})"
    return None


def check_sources(sources: Iterable[StockSource]) -> None:
    for source in sources:
        reason = exclusion_of(source)
        if reason is not None:
            raise ValueError(reason)


# --- row schemas -------------------------------------------------------------

def _text(value) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def _first_user_turn(messages, *, role_key="role", content_key="content",
                     user="user") -> str | None:
    """The first user turn of a conversation, after an optional system turn."""
    if not isinstance(messages, list):
        return None
    for message in messages:
        if isinstance(message, Mapping) and message.get(role_key) == user:
            return _text(message.get(content_key))
    return None


def wildchat(row: Mapping):
    # allenai/WildChat-4.8M: `conversation` [{role, content, ...}], `toxic`, `redacted`.
    if row.get("toxic"):
        return None
    prompt = _first_user_turn(row.get("conversation"))
    return None if prompt is None else (prompt, None)


def nemotron_messages(row: Mapping):
    # Nemotron-Post-Training-Dataset-v2: `messages` [{role, content}], `license`, `category`.
    prompt = _first_user_turn(row.get("messages"))
    return None if prompt is None else (prompt, None)


def aya(row: Mapping):
    # CohereLabs/aya_dataset: `inputs`, `targets`, `language`, `annotation_type`.
    prompt = _text(row.get("inputs"))
    return None if prompt is None else (prompt, None)


NUMINA_DROPPED_SOURCES = frozenset({"amc_aime", "olympiads_ref"})  # close to AIME


def numina(row: Mapping):
    # AI-MO/NuminaMath-1.5: `problem`, `answer` ("proof"/"notfound" when none), `source`,
    # `problem_is_valid` ("Yes"/"No").
    if row.get("source") in NUMINA_DROPPED_SOURCES or row.get("problem_is_valid") == "No":
        return None
    prompt = _text(row.get("problem"))
    if prompt is None:
        return None
    answer = _text(row.get("answer"))
    usable = answer is not None and answer.strip().lower() not in {"proof", "notfound"}
    return prompt, ({"answer": answer.strip()} if usable else None)


def open_math_reasoning(row: Mapping):
    # nvidia/OpenMathReasoning: `problem`, `expected_answer`, `problem_type`
    # (has_answer_extracted / converted_proof / no_answer_extracted). Rows repeat a problem
    # once per solution: the exact dedup keeps one.
    prompt = _text(row.get("problem"))
    if prompt is None:
        return None
    answer = _text(row.get("expected_answer"))
    usable = answer is not None and row.get("problem_type") != "no_answer_extracted"
    return prompt, ({"answer": answer.strip()} if usable else None)


def webinstruct(row: Mapping):
    # TIGER-Lab/WebInstruct-verified: `question`, `answer`, `answer_type`, `category`.
    prompt = _text(row.get("question"))
    if prompt is None:
        return None
    answer = _text(row.get("answer"))
    reference = None if answer is None else {"answer": answer.strip(),
                                             "answer_type": row.get("answer_type")}
    return prompt, reference


def _tests(inputs, outputs) -> dict | None:
    if (not isinstance(inputs, list) or not isinstance(outputs, list) or not inputs
            or len(inputs) != len(outputs)):
        return None
    return {"inputs": inputs, "outputs": outputs}


def taco(row: Mapping):
    # BAAI/TACO: `question`, `input_output` (JSON string {inputs, outputs[, fn_name]}).
    prompt = _text(row.get("question"))
    if prompt is None:
        return None
    try:
        io = json.loads(row.get("input_output") or "{}")
    except (TypeError, ValueError):
        io = {}
    tests = _tests(io.get("inputs"), io.get("outputs")) if isinstance(io, dict) else None
    if tests is not None and io.get("fn_name"):
        tests["fn_name"] = io["fn_name"]
    return prompt, (None if tests is None else {"tests": tests})


def code_contests(row: Mapping):
    # deepmind/code_contests: `description`, `public_tests` / `private_tests` /
    # `generated_tests` each {input: [...], output: [...]}.
    prompt = _text(row.get("description"))
    if prompt is None:
        return None
    inputs, outputs = [], []
    for key in ("public_tests", "private_tests"):
        block = row.get(key) or {}
        inputs.extend(block.get("input") or [])
        outputs.extend(block.get("output") or [])
    tests = _tests(inputs, outputs)
    return prompt, (None if tests is None else {"tests": tests})


def open_code_reasoning(row: Mapping):
    # nvidia/OpenCodeReasoning split_0: `input` is the question (split_1 holds "-" and
    # points at TACO / CodeContests rows). No tests here: TACO / CodeContests come first,
    # so a question they carry with tests is kept from them.
    prompt = _text(row.get("input"))
    return None if prompt is None or prompt.strip() == "-" else (prompt, None)


def toolace(row: Mapping):
    # Team-ACE/ToolACE: `system` (the tool list as text), `conversations` [{from, value}].
    user = _first_user_turn(row.get("conversations"), role_key="from", content_key="value")
    system = _text(row.get("system"))
    if user is None or system is None:
        return None
    return f"{system.strip()}\n\n{user}", None


def _unknown_schema(dataset: str) -> RowToPrompt:
    def row_to_prompt(row: Mapping):
        raise NotImplementedError(f"the row schema of {dataset} is not known yet: "
                                  "write its row_to_prompt from the dataset card")
    return row_to_prompt


# --- the table ---------------------------------------------------------------

_V2 = "nvidia/Nemotron-Post-Training-Dataset-v2"
_MULTILINGUAL = ("de", "es", "fr", "it", "ja")

SOURCES: tuple[StockSource, ...] = (
    StockSource("wildchat-4.8m", "allenai/WildChat-4.8M", "train", "chat", "odc-by",
                False, 0.73, wildchat, pii_filter=True),
    StockSource("nemotron-v2-chat", _V2, "chat", "chat", "cc-by-4.0", False, 0.27,
                nemotron_messages),
    StockSource("numinamath-1.5", "AI-MO/NuminaMath-1.5", "train", "math", "apache-2.0",
                True, 0.45, numina),
    StockSource("openmathreasoning", "nvidia/OpenMathReasoning", "cot", "math", "cc-by-4.0",
                True, 0.30, open_math_reasoning),
    StockSource("nemotron-math-v2", "nvidia/Nemotron-Math-v2", "train", "math",
                "cc-by-4.0 / cc-by-sa-4.0 (StackExchange)", True, 0.25,
                _unknown_schema("nvidia/Nemotron-Math-v2")),
    StockSource("aya", "CohereLabs/aya_dataset", "train", "multilingual", "apache-2.0",
                False, 0.30, aya),
    *(StockSource(f"nemotron-v2-multilingual-{lang}", _V2, f"multilingual_{lang}",
                  "multilingual", "cc-by-4.0", False, round(0.70 / len(_MULTILINGUAL), 6),
                  nemotron_messages) for lang in _MULTILINGUAL),
    # Tests first: a question also in OpenCodeReasoning is kept with its tests.
    StockSource("taco", "BAAI/TACO", "train", "code", "apache-2.0", True, 0.10, taco),
    StockSource("code-contests", "deepmind/code_contests", "train", "code", "cc-by-4.0",
                True, 0.06, code_contests),
    StockSource("rstar-coder", "microsoft/rStar-Coder", "train", "code", "cc-by-4.0", True,
                0.70, _unknown_schema("microsoft/rStar-Coder (tests in separate configs)"),
                config="synthetic_rl_testcase"),
    StockSource("open-code-reasoning", "nvidia/OpenCodeReasoning", "split_0", "code",
                "cc-by-4.0", False, 0.06, open_code_reasoning, config="split_0"),
    StockSource("nemotron-cp-v1", "nvidia/Nemotron-Competitive-Programming-v1", "train",
                "code", "cc-by-4.0", True, 0.08,
                _unknown_schema("nvidia/Nemotron-Competitive-Programming-v1")),
    StockSource("webinstruct-verified", "TIGER-Lab/WebInstruct-verified", "train", "science",
                "apache-2.0", True, 0.50, webinstruct),
    StockSource("nemotron-science-v1", "nvidia/Nemotron-Science-v1", "train", "science",
                "cc-by-4.0", True, 0.50, _unknown_schema("nvidia/Nemotron-Science-v1")),
    # Instruction following and tools are "partly" verifiable: no grader yet, n = 1.
    StockSource("nemotron-if-chat-v1", "nvidia/Nemotron-Instruction-Following-Chat-v1",
                "train", "instruction_following", "cc-by-4.0", False, 1.0,
                _unknown_schema("nvidia/Nemotron-Instruction-Following-Chat-v1")),
    StockSource("nemotron-v1-tool-calling", "nvidia/Nemotron-Post-Training-Dataset-v1",
                "tool_calling", "tools", "cc-by-4.0", False, 0.95,
                _unknown_schema("Nemotron-Post-Training-Dataset-v1 tool_calling (tool schemas)")),
    StockSource("toolace", "Team-ACE/ToolACE", "train", "tools", "apache-2.0", False, 0.05,
                toolace),
)


def stream_hf_rows(source: StockSource) -> Iterable[Mapping]:
    """A source's rows, streamed from the Hub (never called by tests)."""
    from datasets import load_dataset

    return load_dataset(source.hf_repo, source.config, split=source.split, streaming=True)


__all__ = [
    "DOMAIN_WEIGHTS",
    "EXCLUDED",
    "SOURCES",
    "StockSource",
    "check_sources",
    "exclusion_of",
    "stream_hf_rows",
]
