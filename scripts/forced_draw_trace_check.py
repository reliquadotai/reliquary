"""GPU check that the forced draw lands on the right completion position, preemption included.

Generates forced rollouts through ``VLLMRolloutGenerator`` (so through ``forced_draw_engine``) with the
processor's trace on, then checks, for every rollout, that the traced positions are exactly
``base_offset .. base_offset+len-1`` (no gap, no repeat) and that the traced pick at each one is the output
token there. One position at the output length is allowed: after a stop token vLLM's async step samples once
more and throws the sample away. A small KV cache (``--kv-cache-bytes``) with many concurrent rollouts forces
preemption.

    RELIQUARY_FORCED_DRAW_TRACE=/root/trace.jsonl python scripts/forced_draw_trace_check.py MODEL \
        --prompts 64 --rollouts 8 --max-tokens 2048 --kv-cache-bytes 1.2e9 --max-num-seqs 40 \
        --trace /root/trace.jsonl

Prints ``TRACE_OK positions=<n> preemptions=<k>`` and exits 0, or names the first offending
(prompt_idx, rollout, position) and exits 1.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from typing import Any, Iterable

Key = tuple[int, int]

TOPICS = (
    "the history of the printing press and its effect on science",
    "how a city water network is designed, from reservoir to tap",
    "the trade-offs between hash tables and balanced search trees, with code",
    "a week-long training plan for a first half marathon, day by day",
    "how vaccines are tested, from the lab to approval",
    "the causes and consequences of the 1929 stock market crash",
    "how to prove that there are infinitely many primes, three different ways",
    "the life cycle of a star, from nebula to remnant",
)


def check_trace(rollouts: dict[Key, tuple[int, list[int]]],
                lines: Iterable[dict[str, Any]]) -> tuple[int, tuple[int, int, int, str] | None]:
    """``rollouts``: (prompt_idx, rollout_index) -> (base_offset, output tokens). Returns the number of checked
    positions and the first fault as (prompt_idx, rollout_index, position, reason), or None."""
    traced: dict[Key, dict[int, int]] = defaultdict(dict)
    for line in lines:
        key = (int(line["prompt_idx"]), int(line["rollout_index"]))
        if key not in rollouts:
            continue
        position, pick = int(line["position"]), int(line["pick"])
        base, output = rollouts[key]
        if position in traced[key]:
            return 0, (*key, position, "repeated")
        if position < base:
            return 0, (*key, position, "before base_offset")
        if position > base + len(output):
            return 0, (*key, position, "past the output")
        traced[key][position] = pick
    checked = 0
    for key in sorted(rollouts):
        base, output = rollouts[key]
        seen = traced.get(key, {})
        for j, token in enumerate(output):
            if base + j not in seen:
                return checked, (*key, base + j, "missing")
            if seen[base + j] != int(token):
                return checked, (*key, base + j, "pick differs from output")
            checked += 1
    return checked, None


def _preemptions(llm: Any) -> int | None:
    try:
        return int(sum(getattr(m, "value", 0) for m in llm.get_metrics() if "preempt" in m.name))
    except Exception:  # metrics are a convenience: the position check does not depend on them
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model")
    parser.add_argument("--prompts", type=int, default=64)
    parser.add_argument("--rollouts", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--max-num-seqs", type=int, default=80, help="a hybrid model caps it by its state cache")
    parser.add_argument("--kv-cache-bytes", type=float, default=None, help="small: forces preemption")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    parser.add_argument("--trace", required=True)
    args = parser.parse_args(argv)
    if os.environ.get("RELIQUARY_FORCED_DRAW_TRACE") != args.trace:
        parser.error("set RELIQUARY_FORCED_DRAW_TRACE to the --trace path before starting")
    if os.path.exists(args.trace):
        os.remove(args.trace)

    from transformers import AutoTokenizer

    from reliquary.miner.vllm_generation import VLLMRolloutGenerator, forced_seed_extra_args

    extra_engine = {"limit_mm_per_prompt": {"image": 0, "video": 0}, "disable_log_stats": False}
    if args.kv_cache_bytes:
        extra_engine["kv_cache_memory_bytes"] = int(args.kv_cache_bytes)

    class _Generator(VLLMRolloutGenerator):
        def _build(self, model_path: str, revision: str | None) -> Any:
            self._settings.update(extra_engine)
            return super()._build(model_path, revision)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    generator = _Generator(args.model, max_model_len=args.max_tokens + 1024,
                           gpu_memory_utilization=args.gpu_memory_utilization, max_num_seqs=args.max_num_seqs)
    groups, rollouts_meta = [], []
    for i in range(args.prompts):
        text = f"Write a long, detailed explanation of {TOPICS[i % len(TOPICS)]}. (Request {i}.)"
        ids = tokenizer.apply_chat_template([{"role": "user", "content": text}], tools=[], add_generation_prompt=True,
                                            tokenize=True, return_dict=True)["input_ids"]
        ids = ids[0] if ids and isinstance(ids[0], list) else ids
        extra = [forced_seed_extra_args(randomness="7e" * 32, prompt_idx=i, checkpoint_hash="trace-check",
                                        rollout_index=r, base_offset=7 * r) for r in range(args.rollouts)]
        groups.append((list(ids), extra, args.max_tokens))
        rollouts_meta.append([7 * r for r in range(args.rollouts)])
    eos = [int(t) for t in ([tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else [])]
    outputs = generator.generate_batch(groups, eos_ids=eos)
    rollouts = {(i, r): (rollouts_meta[i][r], list(outputs[i][r]))
                for i in range(args.prompts) for r in range(args.rollouts)}
    with open(args.trace) as handle:
        checked, fault = check_trace(rollouts, (json.loads(line) for line in handle))
    preemptions = _preemptions(generator._llm)
    if fault is not None:
        print(f"TRACE_FAIL prompt_idx={fault[0]} rollout={fault[1]} position={fault[2]}: {fault[3]} "
              f"(checked {checked})")
        return 1
    print(f"TRACE_OK positions={checked} preemptions={preemptions}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
