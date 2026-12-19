# LoRA market, phase 0: Qwen4 LoRA gate - Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure on GPU whether Qwen/Qwen4-35B-A3B LoRA adapters work end to end for the per-base LoRA market (miner generation under the forced draw, audit with the adapter, training side), and produce the work-unit factor table (f by context length, g for input tokens).

**Architecture:** Three repo pieces (a synthetic adapter builder, an adapter applier for the HF auditor, and two GPU scripts: a LoRA draw check and a work-unit bench) run on one rented 1xH200 Lium pod on the qwen4 vLLM image, following the T28/T29 lab pattern (`~/rl-engine-choice/lab/results/t28`, `t29`). A separate read-only probe says what the Miles fork lacks to train a Qwen4 LoRA. Results stay out of the repo.

**Tech Stack:** Python 3.11 locally / 3.14 on the qwen4 image, vLLM qwen4 build (V2 runner, `reliquary.miner.vllm_forced_draw_v2` via `forced_draw_engine()`), transformers >=5.27,<5.29 (HF auditor), safetensors, torch.

**Spec:** Claude Doc "Marché LoRA par base — design" https://claude.ai/artifact/4v9TdePyFkDmMoTBrFbhiD (sections "Vérification et cartes d'audit", "Paie", "Approches et phases"). Branch `feat/lora-market`, based on `docs/qwen4-moe-routing-audit` (74b9e4f5: forced draw V2, Qwen4 architecture).

## Global Constraints

- Base model: `Qwen/Qwen4-35B-A3B`, BF16, architecture `Qwen4MoeForConditionalGeneration`, served text-only; on pods at `/data/models/bf16`.
- Engine: image `vllm/vllm-openai:qwen4` (vLLM 0.1.dev26393+gf247de72b, V2 runner only); set `VLLM_USE_V2_MODEL_RUNNER=1`; forced draw processor from `forced_draw_engine()`; fp32 head via `hf_overrides={"head_dtype": "float32"}`; `enable_return_routed_experts=True`.
- Adapters: rank 32 (`LoraSpec.max_lora_rank`), vLLM `max_lora_rank=32`, `max_loras` up to 32.
- Audit: HF BF16, fp32 head, the miner's routing replayed (as `t28/audit.py`), pick recomputed with `reliquary.environment.forced_sampling.pick_rows` / `u_at`.
- Gate thresholds: per draw kind, mean match >= 0.98 on adapter sequences, and within 0.005 of the same run's no-adapter mean (T28 no-adapter: gumbel_max 0.9928, inverse_cdf 0.9911).
- No measured results, goldens or bench JSON committed: results go to `~/rl-engine-choice/lab/results/t30/` (repo rule).
- GPU: one Lium 1xH200 pod per run, deleted when done, user go before renting; pick a node with high download speed, model shards pulled with parallel curls (T29 tip).
- Local tests: `pytest -n 2` at most, venv outside /tmp (`~/Catalyst-speed` venv + `PYTHONPATH`).

## Review Focus

1. A target module the qwen4 vLLM build does not accept for LoRA (expert weights, linear-attention projections): the check must name the refused modules and go on with the accepted ones, not crash. (Task 3 test `test_split_targets_reports_refused_modules`.)
2. Mixed batches: an adapter's sequences must be token-identical whether its requests run alone or mixed with other adapters and with base requests. (Task 3 `invariance` check, Task 4 run.)
3. Preemption with adapters (re-prefill under LoRA) must keep the forced draw exact. (Task 4 runs the trace check with a 1.2e9-byte KV cache.)
4. An adapter whose B is too small changes nothing and proves nothing: the check must require a measurable effect. (Task 3 test `test_adapter_effect_counts_differing_sequences`.)
5. Long contexts on the bench must fit `max_model_len`; a bucket that does not fit is reported as skipped, not as a zero rate. (Task 5 test `test_factors_skip_missing_buckets`.)

---

### Task 1: Synthetic adapter builder

**Files:**
- Create: `reliquary/lora/__init__.py` (empty), `reliquary/lora/synthetic.py`
- Create: `scripts/make_test_lora.py`
- Test: `tests/unit/test_lora_synthetic.py`

**Interfaces:**
- Produces: `linear_weights(model_dir: Path) -> dict[str, tuple[int, int]]` (weight name without `.weight` -> (out, in), read from the safetensors headers only, never the tensors); `build_adapter(shapes: dict[str, tuple[int, int]], targets: tuple[str, ...], rank: int, seed: int, b_std: float) -> dict[str, torch.Tensor]`; `write_adapter(out_dir: Path, tensors: dict[str, torch.Tensor], *, rank: int, alpha: int, targets: tuple[str, ...], base_model: str) -> None`.
- Key naming (PEFT): `base_model.model.<module>.lora_A.weight` shape (rank, in), `base_model.model.<module>.lora_B.weight` shape (out, rank), where `<module>` is the weight name minus `.weight`. A module matches when its name ends with one of `targets` (e.g. `self_attn.q_proj`).

- [ ] **Step 1: Write the failing tests** in `tests/unit/test_lora_synthetic.py`, on a fake checkpoint written to `tmp_path` (two safetensors shards + `model.safetensors.index.json`, tiny tensors):
  - `test_linear_weights_reads_shapes_from_headers` — returns `{"model.layers.0.self_attn.q_proj": (8, 4), ...}` for every 2-D `.weight`, skips 1-D norms.
  - `test_adapter_keys_follow_the_checkpoint_weights` — for `targets=("self_attn.q_proj",)` every key is `base_model.model.model.layers.<i>.self_attn.q_proj.lora_{A,B}.weight`, one pair per layer.
  - `test_adapter_shapes_match_weight_shapes` — A is (rank, in), B is (out, rank).
  - `test_same_seed_same_adapter` / `test_other_seed_other_adapter`.
  - `test_b_is_nonzero_and_small` — `0 < B.abs().max() < 10 * b_std`.
  - `test_write_adapter_round_trips` — `adapter_config.json` has `r`, `lora_alpha`, `target_modules`, `base_model_name_or_path`, `peft_type: "LORA"`; tensors reload equal.
- [ ] **Step 2: Run** `pytest tests/unit/test_lora_synthetic.py -q` — expected FAIL (module missing).
- [ ] **Step 3: Implement** the three functions; A from `torch.randn(..., generator)` scaled by `1/sqrt(in)`, B from `torch.randn * b_std`, both float32 then stored bf16. `scripts/make_test_lora.py MODEL_DIR OUT_DIR --targets ... --rank 32 --seed N --b-std 0.02 --count K` writes `OUT_DIR/a<seed>/` for K seeds.
- [ ] **Step 4: Run** the tests — expected PASS.
- [ ] **Step 5: Commit** `feat(lora): synthetic PEFT adapters shaped on a checkpoint's own weights`.

### Task 2: Adapter applier for the HF auditor

**Files:**
- Create: `reliquary/lora/apply.py`
- Test: `tests/unit/test_lora_apply.py`

**Interfaces:**
- Consumes: the PEFT layout of Task 1.
- Produces: `attach_lora(model: torch.nn.Module, adapter_dir: Path) -> Callable[[], None]` — registers a forward hook on each targeted `nn.Linear` adding `(x @ A.T @ B.T) * (alpha / r)` to its output, computed in the input's dtype (unmerged, as vLLM's LoRA kernels compute it), returns a function that removes the hooks; raises `KeyError` naming the first adapter module the model does not have. Phase 2's audit executor reuses it.

- [ ] **Step 1: Write the failing tests** on a tiny `nn.Sequential` of named Linears:
  - `test_attached_output_equals_merged_weights` — output with hooks equals the output of a copy whose weight is `W + (alpha/r) * B @ A`, `atol=1e-5` in float32.
  - `test_detach_restores_the_base_output`.
  - `test_unknown_module_raises_naming_it`.
  - `test_untargeted_modules_are_untouched`.
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement.** **Step 4: Run** — PASS.
- [ ] **Step 5: Commit** `feat(lora): apply a PEFT adapter to an HF model with forward hooks`.

### Task 3: LoRA draw check (GPU script, pure helpers tested locally)

**Files:**
- Create: `scripts/lora_draw_check.py` (subcommands `generate`, `audit`)
- Test: `tests/unit/test_lora_draw_check.py` (pure helpers only)

**Interfaces:**
- Consumes: `forced_draw_engine()`, `forced_seed_extra_args` (`reliquary/miner/vllm_generation.py`), `attach_lora` (Task 2), `pick_rows`/`u_at`, the routing-replay router patch of `~/rl-engine-choice/lab/results/t28/audit.py` (copied into the script as `patch_routers(model) -> dict`).
- Produces (helpers, importable): `split_targets(requested: tuple[str, ...], refused: set[str]) -> tuple[tuple[str, ...], tuple[str, ...]]`; `invariance(mixed: dict[Key, list[int]], alone: dict[Key, list[int]]) -> list[Key]` (keys whose tokens differ); `adapter_effect(base: dict[int, list[int]], adapted: dict[int, list[int]]) -> float` (share of prompts whose completion differs); `gate(stats: dict[str, dict[str, float]], base: dict[str, float], floor: float = 0.98, slack: float = 0.005) -> list[str]` (failure messages, empty = pass). `Key = (adapter: str, prompt_idx: int, rollout: int)`, `"base"` for no adapter.
- `generate MODEL OUT.pt --adapters DIR... --prompts 32 --rollouts 2 --max-tokens 1536 [--kv-cache-bytes B] [--max-num-seqs N]`: one LLM with `enable_lora=True, max_loras=len(adapters), max_lora_rank=32`, routed experts returned; pass 1 = every (prompt, rollout) for base and every adapter in one mixed batch; pass 2 = each adapter alone; saves both with routing, prints one JSON line with `tokens`, `tok_s`, `refused_modules`, `invariance_faults`, `effect` per adapter, and `DRAW_CHECK_GEN_OK` or the first fault.
- `audit MODEL OUT.pt --adapters DIR...`: per sequence, `attach_lora` for its adapter (none for base), routing replayed, match per (adapter, draw kind); prints the stats JSON and `LORA_GATE_PASS` or each `gate` failure.

- [ ] **Step 1: Write the failing tests:** `test_split_targets_reports_refused_modules`, `test_invariance_lists_differing_keys_only`, `test_adapter_effect_counts_differing_sequences`, `test_gate_passes_within_floor_and_slack`, `test_gate_fails_below_floor`, `test_gate_fails_past_slack_from_base`.
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement** helpers and both subcommands (GPU paths not unit-tested). **Step 4: Run** — PASS; also `python scripts/lora_draw_check.py --help` exits 0 without vLLM installed (imports inside subcommands).
- [ ] **Step 5: Commit** `feat(scripts): LoRA draw check, mixed adapters under the forced draw and audit with the adapter`.

### Task 4: GPU run T30 (draw check)

**Files:** lab only, `~/rl-engine-choice/lab/t30/{pod.sh,setup.sh,run.sh}`, results in `~/rl-engine-choice/lab/results/t30/`.

- [ ] **Step 1:** User go for one Lium 1xH200 pod on `vllm/vllm-openai:qwen4`, budget cap ~15 $. Copy the worktree to `/root/catalyst`, build the HF venv as `t28/setup.sh`, pull the model to `/data/models/bf16`.
- [ ] **Step 2:** On the pod: `python3 -m pytest tests/unit/test_lora_synthetic.py tests/unit/test_lora_apply.py tests/unit/test_lora_draw_check.py tests/unit/test_vllm_forced_draw_v2.py -q` — expected all pass under the image's Python.
- [ ] **Step 3:** Build adapters: `make_test_lora.py /data/models/bf16 /data/adapters --targets self_attn.q_proj self_attn.k_proj self_attn.v_proj self_attn.o_proj --count 8` (attention), and a second set adding the expert and linear-attention projections the checkpoint has (names from `linear_weights`).
- [ ] **Step 4:** `generate` free run (8 adapters + base) and preempt run (`--kv-cache-bytes 1.2e9 --max-num-seqs 40`) with `RELIQUARY_FORCED_DRAW_TRACE` on, then `scripts/forced_draw_trace_check.py`-style trace check on both. Expected: `DRAW_CHECK_GEN_OK`, invariance faults 0, effect > 0.5 per adapter, trace 0 mismatch. Record `refused_modules` for the second adapter set.
- [ ] **Step 5:** `audit` on the free run. Expected `LORA_GATE_PASS`.
- [ ] **Step 6:** Fetch results, delete the pod, write `results/t30/SUMMARY.md` (pass/fail per check, refused modules, matches per adapter and draw, cost).

### Task 5: Work-unit bench (f and g)

**Files:**
- Create: `scripts/work_unit_bench.py`
- Test: `tests/unit/test_work_unit_bench.py`

**Interfaces:**
- Produces: `factors(rows: list[dict]) -> dict` where a row is `{"kind": "decode"|"prefill", "context": int, "adapters": int, "tok_s": float}`; returns `{"f": {"<=8k": 1.0, "8k-32k": x, "32k-64k": y, ">64k": z}, "g": g, "lora_overhead": {"1": a, "8": b, "32": c}, "skipped": [...]}` with `f[bucket] = decode_tok_s(1k ctx, 0 adapters) / decode_tok_s(bucket ctx, 0 adapters)` (bucket context = its upper edge, 128k for `>64k`), `g = decode_tok_s(1k, 0) / prefill_tok_s(8k prompt)`, `lora_overhead[n] = decode_tok_s(1k, 0) / decode_tok_s(1k, n)`.
- Bench: for contexts 1k/8k/32k/64k/128k (filler prompts of exact token length), a full batch (`max_num_seqs` until KV is full) generating 512 tokens; adapters 0/1/8/32 at 1k; prefill = 8k prompts with `max_tokens=1`. Prints rows JSON then `factors`.

- [ ] **Step 1: Failing tests:** `test_factors_from_rows`, `test_factors_skip_missing_buckets` (a bucket with no row is listed in `skipped`, not set to 0), `test_lora_overhead_ratio`.
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement.** **Step 4: Run** — PASS.
- [ ] **Step 5: Commit** `feat(scripts): work-unit bench, context and input-token cost factors`.
- [ ] **Step 6: GPU (T30 pod, after Task 4):** run the bench with `--max-model-len 131072`; save rows and factors to `results/t30/bench.json`; add the table to `SUMMARY.md`.

### Task 6: Miles probe (read-only)

**Files:** none in the repo; finding written to `results/t30/miles-qwen4.md`.

- [ ] **Step 1:** In `/home/ubuntu/miles-lora-rl` (reliquadotai/miles `reliq/main`), list what the Qwen3.5 MoE LoRA path needs per model (`miles_plugins/mbridge/qwen3_5.py`, `miles/backends/fsdp_utils/adaptations/specs/qwen3_5.py`, `miles/utils/lora/hf_lora_targets.py`, the tinker gateway's model type switch) and whether `Qwen4MoeForConditionalGeneration` has each piece.
- [ ] **Step 2:** Compare Qwen4's module names (from `linear_weights` on the checkpoint index, run on the T30 pod) with Qwen3.5-35B-A3B's: same layout or not.
- [ ] **Step 3:** Write the finding: missing pieces, estimated size, and whether the exported adapter layout (gateway `pack_adapter`) matches what Task 4 found vLLM accepts. This sizes the training work; it does not block Tasks 1-5.

### Task 7: Gate report

- [ ] **Step 1:** Summarise T30 for the user (French): gate pass or fail per check, f/g table, LoRA overhead, the Miles gap.
- [ ] **Step 2:** On pass, fill the factor table in the design doc's "Paie" section and move to the phase 1 plan; on fail, name the failing piece and the options.
- [ ] **Step 3:** Update the memory note `project_full_lora_fleet_direction_2026_12_18.md`.
