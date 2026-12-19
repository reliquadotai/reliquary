# Qwen4 routing on the market: GPU gate (2026-12-18)

One H200 with the qwen4 image (`vllm/vllm-openai@sha256:5db74326…`, vLLM `0.1.dev26393+gf247de72b`) and
transformers 5.27.1. The gate is `scripts/moe_routing_gate.py`, which runs in one process:
- a `TinkerMiner` on `VLLMRolloutGenerator(routing=True)`;
- the market with its reveal book and windows;
- a reveal of every sequence;
- the HF replay (`RouterReplay`, BF16, fp32 head) with the sequence's adapter attached.

The run used 32 prompts × 2 rollouts for the base and for each of 8 synthetic rank-32 attention adapters, which is
576 sequences of 1,536 tokens per run. The engine ran with `max_lora_rank` 32 and 8 LoRA slots.

| run | preemptions | mean match (base / adapters) | worst sequence | highest 16-sequence window | result |
|---|---|---|---|---|---|
| T=1 | 158 | 0.9889 / 0.9883-0.9894 | 0.9756 | 0.088 % | `ROUTING_GATE_PASS` |
| T=1, KV cache 1.2 GB, 40 sequences | 535 | 0.9887 / 0.9857-0.9875 | 0.9722 | 0.128 % | `ROUTING_GATE_PASS` |
| T=0.6 | 134 | 0.9896 / 0.9888-0.9899 | 0.9756 | 0.074 % | `ROUTING_GATE_PASS` |

In every run:
- all 288 jobs were served;
- each of the 576 reveals matched its commitment;
- the routing rows equalled prompt + completion - 1;
- no honest sequence fell under the per-sequence floor (0.95);
- no honest window came near the group threshold (0.30 %).

The draw is the market's `gumbel_max` at the job's temperature.

With `max_lora_rank` 128 and 8 slots, the engine runs out of memory at start-up (138.8 GiB used). vLLM preallocates
LoRA buffers for the routed experts in proportion to that rank.
