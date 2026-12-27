"""Intake of eval and batch orders for a base market: which bases have one, prompts as token ids, and the
order's delivery deadline from the market's own signals."""
from __future__ import annotations

import json
import logging
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping

BASE_MARKETS_ENV = "RELIQUARY_BASE_MARKETS"
FRONT_URL_ENV = "RELIQUARY_RL_FRONT_URL"
DEFAULT_DEADLINE_S = 86400.0
# An order has this many times what the whole fleet would take, and no less than ``DEADLINE_MIN_S``: the time in which
# the cheapest miners can do it alone. The market aims at the same with the real lengths (``deadline.py``).
DEADLINE_TIMES, DEADLINE_MIN_S = 3.0, 900.0
# An agentic market order's episodes are audited in one prefill each: their total tokens stay under this.
EPISODE_MAX_TOKENS_ENV = "RELIQUARY_AUDIT_EPISODE_MAX_TOKENS"
EPISODE_MAX_TOKENS = 65536
logger = logging.getLogger(__name__)


def market_bases(env: Mapping[str, str]) -> set[str]:
    """The base model ids with a market (the supervisor's own parsing rule)."""
    return {b.strip() for b in str(env.get(BASE_MARKETS_ENV, "")).split(",") if b.strip()}


def episode_token_cap(env: Mapping[str, str]) -> int:
    """The most total tokens an agentic market order's episode may hold (``EPISODE_MAX_TOKENS_ENV``)."""
    raw = str(env.get(EPISODE_MAX_TOKENS_ENV, "")).strip()
    return int(raw) if raw else EPISODE_MAX_TOKENS


def episode_cap_refusal(episode: Mapping, env: Mapping[str, str]) -> str | None:
    """Why an agentic market order's episode is refused (over the audit's one-prefill cap), None when it fits."""
    total, cap = int(episode["max_total_tokens"]), episode_token_cap(env)
    if total > cap:
        return f"episode_too_long: {total} total tokens, a market order's episode holds at most {cap}"
    return None


def render_rows(rows: list[dict], *, tokenizer, thinking: bool) -> list[dict]:
    """Rows with ``messages`` become rows with ``prompt_token_ids`` (the chat template, generation prompt
    added); rows already in ids are unchanged."""
    out = []
    for row in rows:
        if "messages" not in row:
            out.append(row)
            continue
        text = tokenizer.apply_chat_template(
            row["messages"], add_generation_prompt=True, tokenize=False, enable_thinking=bool(thinking))
        encoded = tokenizer.encode(text, add_special_tokens=False)
        ids = [int(i) for i in getattr(encoded, "ids", encoded)]
        out.append({**{k: v for k, v in row.items() if k != "messages"}, "prompt_token_ids": ids})
    return out


def expected_units(prompt_count: int, samples: int, max_new_tokens: int, mean_prompt_tokens: float) -> float:
    """Work of an order at full length: every sample generates ``max_new_tokens`` after its prompt."""
    return float(prompt_count) * samples * (max_new_tokens + mean_prompt_tokens)


def deadline_for(expected_units: float, signals: Mapping | None, *, now: float, margin: float = DEADLINE_TIMES,
                 default_s: float = DEFAULT_DEADLINE_S) -> float:
    """``now + margin x (committed + units) / fleet_units_s``, ``DEADLINE_MIN_S`` at least; ``now + default_s`` without
    signals."""
    if not signals:
        return now + default_s
    committed = sum(float((c or {}).get("remaining_units", 0.0))
                    for c in (signals.get("committed") or {}).values())
    fleet = max(float(signals.get("fleet_units_s") or 0.0), 1.0)
    return now + max(DEADLINE_MIN_S, margin * (committed + expected_units) / fleet)


def fetch_signals(env: Mapping[str, str], model: str, revision: str, *, timeout: float = 5.0,
                  opener: Callable = urllib.request.urlopen) -> dict | None:
    """The base's market signals through the RL front: a listed task of this base (``GET /rl/tasks``), then its
    ``/market``. None, with a warning, when the front is set and answers nothing usable; None when it is unset."""
    front = str(env.get(FRONT_URL_ENV, "")).strip().rstrip("/")
    if not front:
        return None

    def read(path: str):
        with opener(f"{front}{path}", timeout=timeout) as response:
            return json.loads(response.read())

    try:
        listed = read("/rl/tasks")
        task = next((t["task_id"] for t in listed if isinstance(t, dict) and isinstance(t.get("model"), dict)
                     and t["model"].get("id") == model and t["model"].get("revision") == revision), None)
        if task is None:
            logger.warning("base market signals: no task of %s@%s is listed; default deadline", model, revision)
            return None
        doc = read(f"/rl/{urllib.parse.quote(str(task), safe='')}/market")
    except Exception as exc:
        logger.warning("base market signals unavailable (%r); default deadline", exc)
        return None
    return doc if isinstance(doc, dict) else None
