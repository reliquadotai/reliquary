# Forced draw on the vLLM V2 runner, Qwen4-35B-A3B (December 2026)

Image `vllm/vllm-openai:qwen4`, amd64 `sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae`
(vLLM `0.1.dev26393+gf247de72b`, Python 3.14.10, V2 model runner only). Model `Qwen/Qwen4-35B-A3B` at
`c93e56b88723044caa5fb44d752795e41f7a0cc8`, BF16. One H200 per run. The engines ask for an fp32 LM head through
`hf_overrides={"head_dtype": "float32"}`. Upstream, `LogitsProcessor` applies `head_dtype` for every model, but
this build's commit is not public and the head's dtype was not measured on it. That check is still open (see
the end of this file).

## Repo trace check (2026-12-18)

The repo was installed by `PYTHONPATH`. The engine was built by `VLLMRolloutGenerator`, so `forced_draw_engine`
picked `ForcedDrawV2Processor`. Each run had 32 prompts × 4 rollouts, `base_offset = 7 × rollout`, the active
profile's draw and a maximum of 2048 tokens.

```
RELIQUARY_FORCED_DRAW_TRACE=$T python scripts/forced_draw_trace_check.py MODEL --prompts 32 --rollouts 4 \
    --max-tokens 2048 --trace $T --kv-cache-bytes 1.2e9 --max-num-seqs 40     # preemption
RELIQUARY_FORCED_DRAW_TRACE=$T python scripts/forced_draw_trace_check.py MODEL --prompts 32 --rollouts 4 \
    --max-tokens 2048 --trace $T --max-num-seqs 128                           # no preemption
```

| run | result |
|---|---|
| KV cache 1.2 GB, 40 sequences | `TRACE_OK positions=262111 preemptions=124` |
| free, 128 sequences | `TRACE_OK positions=262144 preemptions=0` |

Unit tests under the image's Python: `test_vllm_forced_draw_v2.py`, `test_vllm_forced_seed.py` and
`test_forced_draw_trace_check.py` give 54 passed and 1 failed. The failing test,
`test_the_engine_is_only_built_when_none_is_supplied`, expects a host without vLLM.

The engine starts without `trust_remote_code`. The tokenizer needs it to build prompts (`tokenization_qwen4.py`).
vLLM logs one warning at start-up: its chat-rendering warmup is refused because the `qwen4` tokenizer mode requires
native chat encoding. Generation from token ids is not affected.

## Prototype spike (2026-12-17)

This spike ran the same processor code, with the engine built directly. It covered 128 requests: 64 prompts, each
with one `gumbel_max` rollout at T=1 and one `inverse_cdf` rollout at T=0.6, top_k 20, top_p 0.95.

- **Trace.** About 390k forced positions with 0 missing or wrong, with and without heavy preemption. The
  prototype's first version crashed on a partial re-prefill chunk, at completion position −50. Skipping rows
  below `prefill_len` fixed it.
- **Step after a stop token.** Early-stopped requests trace one position past their output: vLLM's async step,
  whose sample it discards.
- **Throughput.** 2,910 tokens/s without preemption.
- **HF audit.** The auditor ran in BF16 with an fp32 head, replayed the miner's routing and recomputed the forced
  pick:

  | draw | token-weighted match | worst sequence |
  |---|---|---|
  | `gumbel_max` | 0.9928 | 0.9831 |
  | `inverse_cdf` | 0.9911 | 0.9753 |

- **First-token raw logprob, vLLM against HF fp32 head.** Median |diff| 0.0068, max 0.28.

## The qwen4 images and the fp32 head (2026-12-18)

One H200 ran the install steps of `Dockerfile.miner-qwen4` on the pinned image, and those of
`docker/Dockerfile.audit-env-qwen4` (no Docker, same commands).

**Miner image**
- The package imports and `reliquary corpus mine --help` runs.
- The trace check through the installed package gives `TRACE_OK positions=262111 preemptions=124`.
- `renderers` has no release for Python 3.14, and `reliquary-harness[qwen]` pins one, so the image installs the
  harness without that extra.

**Audit env**
- torch 2.7.0+cu128, transformers 5.27.1, huggingface-hub 2.8.0, flash-linear-attention 0.5.0. It imports the
  executor.
- Qwen4 loads text-only (`Qwen4MoeForCausalLM`).
- transformers 5.27's `auto` experts implementation fails on torch 2.7 (`memory_clock_rate`), so
  `load_text_only_model` fixes `grouped_mm` for Qwen4. `batched_mm` gives the same logits.

**fp32 head** (64 prompts, first-token raw logprobs, vLLM's top 20)

| check | result |
|---|---|
| vLLM with `hf_overrides={"head_dtype": "float32"}` against vLLM without | every row differs, mean \|diff\| 0.035: the override is applied |
| top-1 token, vLLM fp32 head against HF fp32 head, audit env | median \|diff\| 0.00023 |
| top-1 token, vLLM fp32 head against HF fp32 head, image's torch 2.14 with fla 0.6.2 | median \|diff\| 0.00032 |

At the top-1 token, an fp32 head and a bf16 head on the HF side differ by less than either differs from vLLM. The
comparison cannot rank them; it shows the override is live and the top token matches.

Over vLLM's whole top 20, HF differs by about 0.5 in both environments, while the top token matches to 3e-4. That
gap is in the low-probability tail. The forced draw reads the warped head of the distribution (top_k 20, top_p
0.95 at T=0.6, and the T=1 Gumbel draw over the full vocabulary measured 0.993 on the miner's routing in 2026-12-17).
