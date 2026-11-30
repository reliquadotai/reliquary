"""The base task's prompt sources (design §5): prompts only, our teacher writes the answers.

The HF repo ids, configs, splits and row schemas were checked on the Hub on 2026-11-29
(see the table's note); tests never fetch them. ``check_sources`` refuses an excluded
source, a non-commercial licence, or a source left on ``unknown_schema``, before any
streaming starts.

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
    data_files: str | None = None  # parquet files to read instead of the repo's loader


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


def row_licence_refused(row: Mapping) -> bool:
    """A row carrying its own ``license`` (Nemotron v2) under a non-commercial or research-only one."""
    licence = row.get("license") if isinstance(row, Mapping) else None
    return isinstance(licence, str) and bool(_NON_COMMERCIAL.search(licence))


def check_sources(sources: Iterable[StockSource]) -> None:
    """Refuse an excluded source, or one whose row schema is not written, before streaming."""
    for source in sources:
        reason = exclusion_of(source)
        if reason is not None:
            raise ValueError(reason)
        if getattr(source.row_to_prompt, "unknown_schema", False):
            raise ValueError(f"{source.name!r} has no row schema yet (unknown_schema)")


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
    for key in ("public_tests", "private_tests", "generated_tests"):
        block = row.get(key) or {}
        inputs.extend(block.get("input") or [])
        outputs.extend(block.get("output") or [])
    tests = _tests(inputs, outputs)
    return prompt, (None if tests is None else {"tests": tests})


def open_code_reasoning(row: Mapping):
    # nvidia/OpenCodeReasoning split_0: `input` (the question), `dataset`, `split` (of the
    # origin dataset). No tests here: TACO / CodeContests come first, so a question they
    # carry with tests is kept from them. Questions from a test split are dropped.
    prompt = _text(row.get("input"))
    if prompt is None or prompt.strip() == "-" or row.get("split") != "train":
        return None
    return prompt, None


def rstar_coder(row: Mapping):
    # microsoft/rStar-Coder synthetic_rl_testcase: `question`, `inputs` / `outputs` (JSON
    # strings of equal-length lists of stdin / stdout texts).
    prompt = _text(row.get("question"))
    if prompt is None:
        return None
    try:
        tests = _tests(json.loads(row.get("inputs") or "null"), json.loads(row.get("outputs") or "null"))
    except (TypeError, ValueError):
        tests = None
    return prompt, (None if tests is None else {"tests": tests})


def nemotron_math_v2(row: Mapping):
    # nvidia/Nemotron-Math-v2: `problem`, `expected_answer` (majority-checked), `data_source`
    # (aops / stackexchange...), `license` per row.
    prompt = _text(row.get("problem"))
    if prompt is None:
        return None
    answer = _text(row.get("expected_answer"))
    return prompt, (None if answer is None else {"answer": answer.strip()})


def _last_assistant(messages) -> str | None:
    if not isinstance(messages, list):
        return None
    for message in reversed(messages):
        if isinstance(message, Mapping) and message.get("role") == "assistant":
            return _text(message.get("content"))
    return None


def _last_boxed(text: str) -> str | None:
    """The content of the last ``\\boxed{...}``, braces balanced."""
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    depth, i = 1, start + len("\\boxed{")
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return _text(text[i:j])
    return None


_MCQ_LETTER = re.compile(r"(?:Answer\s*(?:is)?\s*:?\s*|Best Answer is\s*)\(?\**([A-J])\b")


def mcq_letter(text: str) -> str | None:
    """The option letter a reply settles on: its last ``\\boxed{X}``, else its last "Answer: X"."""
    boxed = _last_boxed(text)
    letters = ([boxed.strip("() *")] if boxed and len(boxed.strip("() *")) == 1 else
               _MCQ_LETTER.findall(text))
    return letters[-1] if letters and letters[-1] in "ABCDEFGHIJ" else None


def _science_prompt(row: Mapping) -> str | None:
    # Some rows hold "\x08oxed" for "\boxed" (a JSON "\b" escape).
    prompt = _first_user_turn(row.get("messages"))
    return None if prompt is None else prompt.replace("\x08", "\\b")


def nemotron_science_mcq(row: Mapping):
    # nvidia/Nemotron-Science-v1 MCQ: `messages` [user question with lettered options,
    # assistant ending "Answer: E" / "The Best Answer is C" / "\boxed{I}"]. The letter is
    # the generator's answer, not a human key.
    prompt = _science_prompt(row)
    if prompt is None:
        return None
    letter = mcq_letter(_last_assistant(row.get("messages")) or "")
    return prompt, (None if letter is None else {"answer": letter, "kind": "mcq",
                                                  "origin": "dataset generator"})


def nemotron_science_rqa(row: Mapping):
    # nvidia/Nemotron-Science-v1 RQA: `messages` [user asks for a \boxed{} answer, assistant
    # gives it]. The boxed text is the generator's answer.
    prompt = _science_prompt(row)
    if prompt is None:
        return None
    answer = _last_boxed(_last_assistant(row.get("messages")) or "")
    return prompt, (None if answer is None else {"answer": answer, "kind": "boxed",
                                                  "origin": "dataset generator"})


def _with_system(row: Mapping, user: str) -> str:
    """A non-empty system turn folded ahead of the user turn (a stock prompt is one turn)."""
    messages = row.get("messages") or []
    system = next((_text(m.get("content")) for m in messages
                   if isinstance(m, Mapping) and m.get("role") == "system"), None)
    return user if system is None else f"{system.strip()}\n\n{user}"


def nemotron_if_chat(row: Mapping):
    # nvidia/Nemotron-Instruction-Following-Chat-v1 chat_if: `messages` (an empty system turn,
    # then user/assistant turns), `capability_target` ("instruction_following" or "chat").
    # Plain chat rows belong to the chat domain's sources: dropped here.
    if row.get("capability_target") not in (None, "instruction_following"):
        return None
    prompt = _first_user_turn(row.get("messages"))
    return None if prompt is None else (_with_system(row, prompt), None)


def nemotron_structured_outputs(row: Mapping):
    # nvidia/Nemotron-Instruction-Following-Chat-v1 structured_outputs: `messages` (an
    # optional system turn with the format rule, a user turn holding the schema).
    prompt = _first_user_turn(row.get("messages"))
    return None if prompt is None else (_with_system(row, prompt), None)


def nemotron_tool_calling(row: Mapping):
    # Nemotron-Post-Training-Dataset-v1 tool_calling: `messages` (user, then assistant tool
    # calls and tool results), `metadata` (a JSON string {"tools": [OpenAI function specs]}).
    prompt = _first_user_turn(row.get("messages"))
    try:
        metadata = json.loads(row.get("metadata") or "{}")
    except (TypeError, ValueError):
        return None
    tools = metadata.get("tools") if isinstance(metadata, dict) else None
    if prompt is None or not isinstance(tools, list) or not tools:
        return None
    schema = json.dumps(tools, ensure_ascii=False, sort_keys=True)
    return _with_system(row, f"You can call these tools:\n{schema}\n\n{prompt}"), None


def toolace(row: Mapping):
    # Team-ACE/ToolACE: `system` (the tool list as text), `conversations` [{from, value}].
    user = _first_user_turn(row.get("conversations"), role_key="from", content_key="value")
    system = _text(row.get("system"))
    if user is None or system is None:
        return None
    return f"{system.strip()}\n\n{user}", None


def unknown_schema(dataset: str) -> RowToPrompt:
    """A placeholder for a source whose row schema is not written yet: ``check_sources``
    refuses it before any streaming."""
    def row_to_prompt(row: Mapping):
        raise NotImplementedError(f"the row schema of {dataset} is not known yet")
    row_to_prompt.unknown_schema = True
    return row_to_prompt


# --- the table ---------------------------------------------------------------
# Verified on the Hub 2026-11-29 (dataset_info + a 3-row streaming peek through
# row_to_prompt); see the base-task stock report.

_V2 = "nvidia/Nemotron-Post-Training-Dataset-v2"
_MULTILINGUAL = ("de", "es", "fr", "it", "ja")
_MATH_V2_SPLITS = ("high_part00", "high_part01", "high_part02", "medium", "low")
_IF = "nvidia/Nemotron-Instruction-Following-Chat-v1"
_SCIENCE = "nvidia/Nemotron-Science-v1"

SOURCES: tuple[StockSource, ...] = (
    StockSource("wildchat-4.8m", "allenai/WildChat-4.8M", "train", "chat", "odc-by",
                False, 1.0, wildchat, pii_filter=True),
    StockSource("numinamath-1.5", "AI-MO/NuminaMath-1.5", "train", "math", "apache-2.0",
                True, 0.45, numina),
    StockSource("openmathreasoning", "nvidia/OpenMathReasoning", "cot", "math", "cc-by-4.0",
                True, 0.30, open_math_reasoning),
    *(StockSource(f"nemotron-math-v2-{split.replace('_', '-')}", "nvidia/Nemotron-Math-v2",
                  split, "math", "cc-by-4.0 / cc-by-sa-4.0 (StackExchange rows)", True,
                  round(0.25 / len(_MATH_V2_SPLITS), 6), nemotron_math_v2)
      for split in _MATH_V2_SPLITS),
    StockSource("aya", "CohereLabs/aya_dataset", "train", "multilingual", "apache-2.0",
                False, 1.0, aya),
    # Tests first: a question also in OpenCodeReasoning is kept with its tests.
    # TACO ships a loading script (refused by datasets >= 4): read its parquet files.
    StockSource("taco", "BAAI/TACO", "train", "code", "apache-2.0", True, 0.11, taco,
                data_files="hf://datasets/BAAI/TACO/ALL/train-*.parquet"),
    StockSource("code-contests", "deepmind/code_contests", "train", "code", "cc-by-4.0",
                True, 0.07, code_contests),
    StockSource("rstar-coder", "microsoft/rStar-Coder", "train", "code", "cc-by-4.0", True,
                0.76, rstar_coder, config="synthetic_rl_testcase"),
    StockSource("open-code-reasoning", "nvidia/OpenCodeReasoning", "split_0", "code",
                "cc-by-4.0", False, 0.06, open_code_reasoning, config="split_0"),
    StockSource("webinstruct-verified", "TIGER-Lab/WebInstruct-verified", "train", "science",
                "apache-2.0", True, 0.50, webinstruct),
    StockSource("nemotron-science-v1-mcq", _SCIENCE, "MCQ", "science", "cc-by-4.0", True,
                0.38, nemotron_science_mcq),
    StockSource("nemotron-science-v1-rqa", _SCIENCE, "RQA", "science", "cc-by-4.0", True,
                0.12, nemotron_science_rqa),
    # Instruction following and tools are "partly" verifiable: no grader yet, n = 1.
    StockSource("nemotron-if-chat-v1", _IF, "chat_if", "instruction_following",
                "cc-by-4.0 (odc-by-1.0 rows)", False, 0.80, nemotron_if_chat),
    StockSource("nemotron-if-structured-outputs", _IF, "structured_outputs",
                "instruction_following", "cc-by-4.0", False, 0.20, nemotron_structured_outputs),
    StockSource("nemotron-v1-tool-calling", "nvidia/Nemotron-Post-Training-Dataset-v1",
                "tool_calling", "tools", "cc-by-4.0", False, 0.95, nemotron_tool_calling),
    StockSource("toolace", "Team-ACE/ToolACE", "train", "tools", "apache-2.0", False, 0.05,
                toolace),
)


# Nemotron v2 is gated: not peeked (no access here), so kept out of SOURCES. Its schema
# is the card's (`messages`). To use it, accept its terms on the Hub, peek a few rows,
# then move these into SOURCES and set chat to WildChat .73 / v2 chat .27 and
# multilingual to Aya .30 / v2 .14 per language.
GATED_SOURCES: tuple[StockSource, ...] = (
    StockSource("nemotron-v2-chat", _V2, "chat", "chat", "cc-by-4.0", False, 0.27,
                nemotron_messages),
    *(StockSource(f"nemotron-v2-multilingual-{lang}", _V2, f"multilingual_{lang}",
                  "multilingual", "cc-by-4.0", False, round(0.70 / len(_MULTILINGUAL), 6),
                  nemotron_messages) for lang in _MULTILINGUAL),
)

def stream_hf_rows(source: StockSource) -> Iterable[Mapping]:
    """A source's rows, streamed from the Hub (never called by tests)."""
    from datasets import load_dataset

    if source.data_files is not None:
        return load_dataset("parquet", data_files=source.data_files, split="train",
                            streaming=True)
    return load_dataset(source.hf_repo, source.config, split=source.split, streaming=True)


__all__ = [
    "DOMAIN_WEIGHTS",
    "EXCLUDED",
    "GATED_SOURCES",
    "SOURCES",
    "StockSource",
    "check_sources",
    "exclusion_of",
    "mcq_letter",
    "stream_hf_rows",
    "unknown_schema",
]
