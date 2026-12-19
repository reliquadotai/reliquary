"""The protocol's forced draw as a vLLM V2-runner logits processor.

The V2 model runner (the only one in the ``qwen4`` stack's vLLM build) gives a custom processor what the V1
path had to read from runner internals: each request's slot at admission (``add_request``) and, every step, the
slot behind each logits row plus the number of tokens visible to the token being sampled
(``LogitsContext.idx_mapping_np``, ``seq_lens_upper_bound_np``; exact without speculative decoding). The
completion position is that length minus the slot's prompt length, which the runner keeps across preemption,
so no runner method is wrapped. The pick itself is ``vllm_generation``'s: a one-hot of the protocol's choice on
a request sampled greedily.
"""

from __future__ import annotations

import json
import os
from typing import Any

import torch

from reliquary.miner.vllm_generation import (
    FORCED_SEED_KEY, _draw_kind, _forced_state, _one_hot_picks, _uniform,
)

try:  # vLLM is an optional miner dependency; the class must stay importable.
    from vllm.v1.worker.gpu.sample.logits_processor.interface import LogitsProcessor
except ImportError:  # pragma: no cover - exercised on hosts without the V2 runner
    LogitsProcessor = object  # type: ignore[assignment,misc]

TRACE_ENV = "RELIQUARY_FORCED_DRAW_TRACE"


def _forced_args(sampling_params: Any) -> dict[str, Any] | None:
    return dict(getattr(sampling_params, "extra_args", None) or {}).get(FORCED_SEED_KEY) or None


class ForcedDrawV2Processor(LogitsProcessor):  # type: ignore[misc,valid-type]
    """One-hot the forced pick of every forced row, at the position the runner's own lengths give."""

    def __init__(self, vllm_config: Any = None, req_states: Any = None) -> None:
        if getattr(vllm_config, "speculative_config", None) is not None:
            raise RuntimeError("forced draw does not support speculative decoding")
        self._prompt_len = getattr(req_states, "prompt_len", None)
        # Tokens fed at the latest (re)fill: a row whose sequence has not reached it yet is a partial chunk of a
        # (re)prefill, whose sample vLLM throws away; it is left alone and moves nothing.
        self._prefill_len = getattr(req_states, "prefill_len", None)
        self._slots: dict[int, dict[str, Any]] = {}
        self._trace = os.environ.get(TRACE_ENV) or None

    @classmethod
    def validate_params(cls, sampling_params: Any) -> None:
        forced = _forced_args(sampling_params)
        if forced:
            _forced_state(forced)  # a malformed draw fails the request at admission

    def add_request(self, req_idx: int, sampling_params: Any) -> bool:
        forced = _forced_args(sampling_params)
        if not forced:
            self._slots.pop(int(req_idx), None)
            return False
        state = _forced_state(forced)
        state["_trace_key"] = (int(forced["prompt_idx"]), int(forced["rollout_index"]))
        self._slots[int(req_idx)] = state
        return True

    def apply(self, logits: torch.Tensor, ctx: Any) -> torch.Tensor:
        if not self._slots:
            return logits
        prompt_len = self._prompt_len.np
        prefill_len = self._prefill_len.np if self._prefill_len is not None else prompt_len
        rows, draws, kinds, trace = [], [], [], []
        for row, slot in enumerate(ctx.idx_mapping_np.tolist()):
            state = self._slots.get(int(slot))
            if state is None:
                continue
            seq_len = int(ctx.seq_lens_upper_bound_np[row])
            if seq_len < int(prefill_len[slot]):
                continue
            position = seq_len - int(prompt_len[slot])
            if position < 0:
                raise RuntimeError(f"forced draw: slot {slot} at completion position {position}")
            rows.append(row)
            draws.append(_uniform(state, state["offset"] + position))
            kinds.append(_draw_kind(state))
            trace.append((state["_trace_key"], state["offset"] + position))
        if not rows:
            return logits
        forced = _one_hot_picks(logits, rows, draws, keep_other_rows=True, kinds=kinds)
        if self._trace:
            picks = forced[rows].argmax(-1).tolist()
            with open(self._trace, "a") as handle:
                for (key, position), pick in zip(trace, picks):
                    handle.write(json.dumps({"prompt_idx": key[0], "rollout_index": key[1],
                                             "position": position, "pick": pick}) + "\n")
        return forced
