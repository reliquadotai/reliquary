# LoRA Market Phase 2 (Eval and Batch on the Per-Base Market) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eval and batch orders on a base with a market are served by that market's miners, on the base or on a specialist (a registry adapter, trained here or uploaded), audited with the adapter by the base's audit pool, graded and delivered by the existing code, and paid at each miner's offer.

**Architecture:** Approach A of the design. The admin's intake, order records, graders, reports and deliveries stay. New pieces:
- `reliquary/adapters/` (registry, validation, normalisation);
- an order source and an audit coordinator inside `reliquary/base_market/`;
- a per-row adapter (and routing replay) in the existing audit executor.

The market writes the same submission and verdict documents the corpus path writes, so `collect_job_records`, `stored_job_counts().final`, grading and delivery v3 read them unchanged.

**Tech Stack:** Python 3.11+, FastAPI/Starlette, SQLite, safetensors, torch (audit), pytest.

**Spec:** `docs/design/2026-12-18-lora-market-phase2-design.md` (with its "Builder-check answers"). Parent: https://claude.ai/artifact/4v9TdePyFkDmMoTBrFbhiD. Phase 1 plan: `docs/design/2026-12-18-lora-market-phase1-plan.md`.

## Global Constraints

- **Scope:** Qwen4-35B-A3B first. Other families are refused for adapters and market orders until they get `LoraSpec.allowed_targets` and a market.
- **Qwen4 allowed LoRA targets:** `self_attn.{q,k,v,o}_proj`, `linear_attn.{in_proj_qkv,in_proj_z,in_proj_a,in_proj_b,out_proj}`, `shared_expert.{gate,up,down}_proj`. Max rank 32.
- **Audit:** eval orders q = 1.0. Batch orders: 100 % while the (hotkey, base) has fewer than 20 audited passes (probation) or is suspect, then q = the order's `audit_q` (default 0.2). Judge thresholds as today (`job.judge`).
- **Retention:** batch hold 600 s; eval sequences are paid only after their verdict.
- **Draw:** `nonce = sha256(b"reliquary-order-draw-v1" | order_id | prompt_index | seed).hexdigest()[:32]`. Sequence i of a job has rollout index i. The draw kind and warp come from the order: `gumbel_max` with `Warp(t, top_k, top_p, min_p)`; greedy is refused.
- **Miner contract:** additive job fields only. The miner gets token ids, never env code or text.
- **One pay ledger:** the market's `TinkerLedger`. The order source never writes pay documents; verdict documents carry `passed` for grading and, when paid, `lease_price` (pay as bid).
- **Repo rules:**
  - English, short comments.
  - No results or goldens committed.
  - No pricing rationale.
- **Tests:** `/home/ubuntu/Catalyst-speed/.venv/bin/python -m pytest <files> -q -p no:cacheprovider` (at most `-n 2`). Qwen4 HF tests (tiny random model) run in `~/venvs/tf527` when they need transformers ≥ 5.27; skip them cleanly elsewhere.
- **Off by default:** a base not in `RELIQUARY_BASE_MARKETS` keeps the corpus path; nothing changes for it.

## Review Focus

- **Adapter with a disallowed or wrongly-shaped module:** refused at intake with a reason naming the module; never `ready`. Test `test_refuses_disallowed_target_naming_it` (Task 1).
- **Eval sequence failing audit:** re-issued to another miner until a passed sequence exists for every (prompt, sample), or the job's attempts are spent; the eval then turns `final`. Test `test_failed_eval_sequence_is_reissued_then_final` (Task 6).
- **Batch sequence never drawn for audit:** paid after the 600 s hold, counted `passed` for delivery. Test `test_unaudited_batch_sequence_passes_after_hold` (Task 6).
- **Market restart mid-order:** delivered-but-unaudited sequences, pending audits and the per-order progress survive. Test `test_restart_keeps_order_progress_and_pending_audits` (Task 6).
- **Customer uses someone else's private adapter:** refused at intake. Test `test_private_adapter_of_another_account_is_refused` (Task 4).

---

### Task 1: Adapter validation and normalisation

**Files:**
- Create: `reliquary/adapters/__init__.py`, `reliquary/adapters/validate.py`, `reliquary/adapters/normalize.py`
- Modify: `reliquary/models/spec.py` (`LoraSpec.allowed_targets: tuple[str, ...] = ()`); `reliquary/models/families.py` (Qwen4's `LoraSpec`, added by the Qwen4 session in 7ea16929 on its branch — if absent on this branch, add `allowed_targets` to a Qwen4 `LoraSpec` with `gpu_families=("H200",), tp=1, max_lora_rank=32, renderer_thinking="reliquary_qwen4", renderer_no_thinking="reliquary_qwen4_disable_thinking"`, the same values)
- Test: `tests/unit/test_adapters_validate.py`, `tests/unit/test_adapters_normalize.py`

**Interfaces:**
- Produces:
  - `validate.AdapterRefused(ValueError)` carries `.reason: str`.
  - `validate.validate_adapter(adapter_dir: Path, *, family: Family, base_shapes: Mapping[str, tuple[int, int]]) -> ValidAdapter` raises `AdapterRefused`.
    - `ValidAdapter(rank: int, alpha: float, modules: tuple[str, ...], targets: tuple[str, ...])`.
    - `base_shapes` is `reliquary.lora.synthetic.linear_weights(model_dir)`. Module names are matched with `model.language_model.` ↔ `model.` mapping, as `reliquary/lora/apply.VL_TEXT` does.
  - `normalize.normalize_adapter(adapter_dir: Path, *, family: Family) -> tuple[bytes, str]`: canonical tar bytes (sorted members, mtime 0, `adapter_config.json` + `adapter_model.safetensors` in bf16) and their sha256 hex.
    - Qwen4: published form, no fusion.
    - A family without `lora_published_vllm_form` raises `AdapterRefused("family not served")` until a Qwen3.5 market exists (design answer 7).
- **Refusal reasons** (exact strings, the console shows them):
  - `"not a LoRA adapter"`
  - `"unsupported option: <key>"`
  - `"rank <r> over <max>"`
  - `"module not allowed: <name>"`
  - `"unknown module: <name>"`
  - `"shape mismatch: <name>"`
  - `"non-finite weights"`
  - `"pickle weights refused"`
  - `"too large"` (more than 2 GiB of weights)

- [ ] **Step 1: Failing tests:**
  - `test_valid_qwen4_adapter_passes` (use `reliquary.lora.synthetic.build_adapter`/`write_adapter` on a toy `base_shapes` with Qwen4 module names).
  - `test_refuses_disallowed_target_naming_it` (an `mlp_hyper_connection.input_mix_weight_up` module → `"module not allowed: ..."`).
  - `test_refuses_rank_over_max`.
  - `test_refuses_dora_and_rslora`.
  - `test_refuses_shape_mismatch`.
  - `test_refuses_pickle_only_adapter` (`adapter_model.bin`).
  - `test_refuses_nan`.
  - `test_normalize_is_deterministic_and_bf16` (same input → same sha; tensors bf16).
  - `test_normalize_refuses_unserved_family`.
- [ ] **Step 2: Run** — FAIL (module missing).
- [ ] **Step 3: Implement.** Use safetensors header reads for shapes and a full load only for the finiteness check.
- [ ] **Step 4: Run** — PASS.
- [ ] **Step 5: Commit** `feat(adapters): validate and normalise LoRA adapters for a base`.

### Task 2: Adapter registry and admin routes

**Files:**
- Create: `reliquary/adapters/registry.py`
- Modify: `reliquary/admin/service.py` (routes), `reliquary/rl_orders/lora_delivery.py` (register a delivered order's final adapter)
- Test: `tests/unit/test_adapters_registry.py`, `tests/unit/test_admin_adapters.py`

**Interfaces:**
- Consumes: Task 1.
- Produces:
  - **`AdapterEntry`** (frozen dataclass): `sha256, family_id, base_repo, base_revision, rank, targets: tuple, owner: str, visibility: "private"|"public", source: "trained"|"uploaded", status: "validating"|"ready"|"refused", reason: str|None, created_at: float`. Plus `to_dict()` / `from_dict()`.
  - **`AdapterRegistry(store, *, clock)`**, where store is a key/value blob store (`put(key, bytes)`, `get(key) -> bytes|None`, `exists(key)`):
    - `R2Blobs` wraps `rl_orders.pod_delivery.private_client()`; `MemoryBlobs` is for tests.
    - `.add(tar_bytes, sha256, entry) -> AdapterEntry` (idempotent by sha).
    - `.get(sha) -> AdapterEntry|None`.
    - `.mark(sha, status, reason=None)`.
    - `.signed_url(sha, ttl_s=3600) -> str`.
    - `.usable(sha, *, account, family_id, revision) -> AdapterEntry` raises `AdapterRefused("adapter not ready" | "adapter not yours" | "adapter of another base")`.
  - Keys: `adapters/<sha>.tar` and `adapters/<sha>.json`.
  - **`ingest_upload(registry, *, tar_or_dir_bytes, account, family, base_shapes, visibility="private") -> AdapterEntry`:** extract to a temp dir (data filter), validate, normalise, `add` with status `validating` (refused → status `refused`, reason kept).
  - **Admin routes** (bearer = admin token as other `/admin/v1` routes):
    - `POST /admin/v1/adapters` `{object_key, sha256, model, revision, account, visibility}` reads the platform bucket object as uploads do and answers the entry.
    - `GET /admin/v1/adapters/{sha}`.
    - `POST /admin/v1/adapters/{sha}/load-test` `{ok: bool, detail}` from an audit executor (executor token) moves `validating` → `ready` / `refused`.
  - **`lora_delivery`:** on a delivered managed LoRA RL order, its final adapter goes through `ingest_upload(..., source="trained", visibility="private", account=order account)`. Failures are logged, never blocking the delivery.

- [ ] **Step 1: Failing tests:**
  - `test_add_is_idempotent_by_sha`.
  - `test_usable_refuses_private_adapter_of_another_account`.
  - `test_usable_refuses_validating`.
  - `test_ingest_refused_keeps_reason`.
  - `test_admin_upload_route_returns_validating_entry` (TestClient, fake bucket).
  - `test_load_test_moves_to_ready_or_refused`.
  - `test_trained_adapter_registered_on_delivery` (fake delivery).
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement.** **Step 4: Run** — PASS.
- [ ] **Step 5: Commit** `feat(adapters): adapter registry, admin routes, trained adapters registered on delivery`.

### Task 3: Draw spec on market jobs and the miner's forced draw

**Files:**
- Modify: `reliquary/tinker_market/jobs.py` (`SampleJob.draw: dict | None = None` = `{"kind": "gumbel_max"|"inverse_cdf", "t", "top_k", "top_p", "min_p"}`, validated at submit with `forced_sampling.check_draw`; in `lease_view` when set), `reliquary/tinker_market/store.py` (persist), `reliquary/tinker_market/miner.py` (`draw_extra_args(nonce, rollout_index, temperature, draw=None)`: the job's kind and warp when present, today's gumbel_max/temperature otherwise; `pump` passes `job.get("draw")`), `reliquary/tinker_market/routes.py` (gateway job body may carry `draw`)
- Create: `reliquary/base_market/draw.py`
- Test: `tests/unit/test_tinker_market_jobs.py`, `tests/unit/test_tinker_market_miner.py`, `tests/unit/test_base_market_draw.py`

**Interfaces:**
- Produces:
  - `base_market.draw.order_nonce(order_id: str, prompt_index: int, seed: int | None) -> str` (32 hex, per Global Constraints).
  - `base_market.draw.audit_spec(nonce: str, rollout_index: int, draw: dict | None, temperature: float) -> corpus.draw_audit.DrawSpec`, whose `uniforms(positions)` equal `protocol.rl_draw.lease_uniforms(nonce, 0, 0, rollout_index, positions)` and whose warp is the job's.
- [ ] **Step 1: Failing tests:**
  - `test_job_draw_round_trips_store_and_lease_view`.
  - `test_submit_refuses_inverse_cdf_with_min_p`.
  - `test_miner_passes_job_draw_to_forced_seed` (the extra args carry kind and warp).
  - `test_audit_spec_uniforms_equal_lease_uniforms` (several positions and rollout indices).
  - `test_order_nonce_is_stable_and_seed_sensitive`.
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement.** Check how `lease_draw_context` maps to `DrawSpec` (randomness, prompt_idx 0, checkpoint 0, domain). If `DrawSpec.uniforms` cannot reproduce `lease_uniforms`, give `DrawSpec` an optional `lease: bool` that switches its uniforms to `lease_uniforms` (wire key `lease`), and ledger a ruling.
- [ ] **Step 4: Run** — PASS, plus all `tests/unit/test_tinker_market_*.py`.
- [ ] **Step 5: Commit** `feat(base_market): order draw spec on market jobs, the miner draws with it`.

### Task 4: Intake of market orders

**Files:**
- Modify: `reliquary/admin/service.py` (`CreateJob.adapter: str | None`; in `create_job`: market check, adapter check, rendering, quote/deadline, record and entry fields), `reliquary/eval/prompt_source.py` (render a set's `messages` rows to `prompt_token_ids` at intake for market orders)
- Create: `reliquary/base_market/intake.py`
- Test: `tests/unit/test_base_market_intake.py`, `tests/unit/test_admin_market_orders.py`

**Interfaces:**
- Consumes: Task 2 `AdapterRegistry.usable`.
- Produces:
  - `intake.market_bases(env) -> set[str]`, which reads `RELIQUARY_BASE_MARKETS` (same parsing as `rl_supervisor.base_market_from_env`).
  - `intake.render_rows(rows: list[dict], *, tokenizer, thinking: bool) -> list[dict]`: rows with `messages` get `prompt_token_ids` (chat template with `add_generation_prompt=True`, `enable_thinking`), rows already in ids unchanged.
  - `intake.deadline_for(expected_units: float, signals: dict | None, *, now, margin=1.5, default_s=86400) -> float`: `now + margin × (committed + units) / max(fleet_units_s, 1)`, or `now + default_s` without signals.
  - **Order record and manifest fields:** `adapter: {sha256, rank} | None`, `base_market: true`, `deadline_at`. The registry entry params gain `base_market: true`, `adapter_sha256`, `deadline_at` (read back by Task 5).
  - **Refusals:**
    - adapter on a base without a market → 400 `"adapters need a base market"`;
    - adapter not usable → 400 with the registry reason;
    - greedy sampling → refused as today.

- [ ] **Step 1: Failing tests:**
  - `test_render_rows_turns_messages_into_ids`.
  - `test_deadline_from_signals_and_default`.
  - `test_market_order_record_carries_adapter_and_deadline` (admin TestClient with fakes).
  - `test_private_adapter_of_another_account_is_refused`.
  - `test_adapter_on_base_without_market_is_refused`.
  - `test_order_on_base_without_market_is_unchanged` (snapshot of today's fields).
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement.** Fetch the base market signals from `RELIQUARY_RL_FRONT_URL` + `/rl/<any task of the base>/market` when set; absent → default deadline.
- [ ] **Step 4: Run** — PASS, plus the existing admin tests touched (`tests/unit/test_admin*.py`).
- [ ] **Step 5: Commit** `feat(admin): eval and batch orders for a base market, with an optional adapter`.

### Task 5: The order source on the base market

**Files:**
- Create: `reliquary/base_market/orders.py`
- Modify:
  - `reliquary/base_market/runtime.py`: attach order tasks; `OrderRuntime.kind: "tinker"|"order"`; a job source hook per runtime; `BaseBoard.submit` takes an explicit order and class from a source as well as from `CURRENT_ORDER`.
  - `reliquary/base_market/__main__.py`: `base_tasks` also returns corpus-order entries with `params.base_market` on this base; `make_order` builds an order runtime with `Pay(..., settler_kw={"pay_as_bid": True, "collector_from": market.pay_on_from_period})`.
- Test: `tests/unit/test_base_market_orders.py`

**Interfaces:**
- Consumes: Tasks 3, 4; phase 1 `BaseMarket`, `OrderPace`, `TinkerLedger`.
- Produces:
  - **`orders.OrderSource(job: CorpusJobView, *, records, adapter: Adapter | None, factors, clock, window_jobs=64)`:**
    - `job` gives `job_id, prompts (token ids), samples_per_prompt n, max_new_tokens, draw dict, seed, eos ids, kind ("eval"|"gen"), audit_q`.
    - `pending_jobs(limit) -> list[SampleJob]`: prompt-major, one job per prompt with `num_samples = n`. `job_id = f"{order}:{prompt_index}:{attempt}"`, nonce from Task 3, `job_class = "elastic"`, `order_id`.
    - `on_delivered(job, result) -> list[str]`: writes one submission record per sequence and returns their submission ids.
      - Shape of today's `_accepted_record`: `schema "reliquary/corpus-submission-record/v1"`, `submission_id = sha256(job_id|index|miner)`, `job_id = order`, `hotkey`, `cursor = sequence index within the prompt (the draw slot)`, `prompt_index`, `rendered_prompt = ""`, `received_at`, `token_count`, `completions: [{tokens, text: "", proofs: []}]`.
      - Extra keys for the audit: `market: {job_id, index, nonce, draw, adapter_sha256}`.
    - `on_verdict(sid, passed: bool)`: updates progress. A failed sequence re-queues its (prompt, slot) with `attempt + 1` and the failing miner refused, until `MAX_ATTEMPTS = 5`.
    - `progress() -> {"done": int, "needed": int, "remaining_units": float}`.
    - `snapshot()` / `restore()`.
  - **`BaseMarket`** pulls `pending_jobs` for each order runtime with a source in `upkeep_once` (top up to the window) and routes deliveries of `kind == "order"` jobs to `source.on_delivered`, then to the audit coordinator (Task 6).
  - **Pricing:** the ledger `deliver(units, order_id, price)` as phase 1 (pay docs only via the ledger).

- [ ] **Step 1: Failing tests:**
  - `test_source_issues_one_job_per_prompt_with_n_samples`.
  - `test_jobs_carry_nonce_draw_adapter_and_elastic_class`.
  - `test_delivery_writes_submission_records_today_s_shape` (fake record store; keys as above).
  - `test_failed_sequence_reissued_with_miner_refused`.
  - `test_attempts_cap_then_slot_failed`.
  - `test_market_attaches_order_task_and_tops_up_window`.
  - `test_source_snapshot_restore`.
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement.** Reuse `corpus/job.py` loaders for the prompt lines (frozen set rows with `prompt_token_ids`) and its eos ids.
- [ ] **Step 4: Run** — PASS, plus `tests/unit/test_base_market_*.py`.
- [ ] **Step 5: Commit** `feat(base_market): the order source, eval and batch prompts as market jobs`.

### Task 6: The audit coordinator

**Files:**
- Create: `reliquary/base_market/audit.py`
- Modify: `reliquary/base_market/runtime.py` (wire it: deliveries in, executor routes, verdicts out, upkeep), `reliquary/base_market/routes.py` or `runtime.build_base_app` (executor routes)
- Test: `tests/unit/test_base_market_audit.py`

**Interfaces:**
- Consumes: Task 5 submission ids and `market` keys; `corpus.audit_policy` (`AuditParams`, `decision`, `after_pass`, `after_confirmed_failure`, `drawn`); `validator.corpus_miner_states.MinerStates`; `corpus.eval_draw.judge`; `corpus.draw_audit.DrawSpec`; `validator.corpus_audit_protocol` models (`ClaimRequest`, `AuditLease`, `AuditItem`, `AuditResult`); plan 3's `RevealBook` (replay bases).
- Produces:
  - **`audit.AuditCoordinator(*, base: str, records_of: Callable[[str], RecordStore], params_of: Callable[[str], AuditParams], judge_of, randomness: Callable[[], str], reveals=None, clock, state_path)`:**
    - `deliver(order_id, sid, item: dict)`: item = tokens, prompt_len, `DrawSpec` wire (Task 3 `audit_spec`), adapter sha, hotkey, `received_at`, kind. Decides via `decision` with the miner's state from `MinerStates` of the order. Eval kind → always audit.
    - `claim(req: ClaimRequest) -> AuditLease | None`: items of one adapter at a time, up to a token budget. Each item carries `adapter: {sha256, url}` (signed URL) and, on a replay base, `routing` once revealed (a reveal is requested at enqueue; an item waits for it, then a miss is unpaid and uncharged, per plan 3).
    - `result(lease_id, AuditResult)`: `judge` per item, then:
      - write the verdict document in today's shape (`schema "reliquary/corpus-verdict/v1"`, `submission_id, hotkey, token_count, audited_at, passed, audited: true, reason, received_at, forced_draw: {...}`);
      - on pass: `after_pass`, and the ledger pays (`ledger.intake` with a row `{meta: {job_id, index}, admitted: True, paid: True}` under the order);
      - on fail: `after_confirmed_failure` in the order's miners document, market `trust.failed(hk)`, ledger refused row, `source.on_verdict(sid, False)`.
    - `sweep()`: unaudited batch items past `hold_seconds` → verdict `{passed: True, audited: False}`, paid, `on_verdict(sid, True)`. Expired leases go back to the queue.
    - `backlog() -> {"items": int, "units": float, "oldest_s": float}`.
    - `snapshot()` / `restore()` via `state_path` (JSON).
  - **Routes** on the base market app, executor bearer from `RELIQUARY_AUDIT_EXECUTOR_TOKEN`: `POST /rl/internal/audit/claim|heartbeat`, `POST /rl/internal/audit/{lease_id}/result`, with the same bodies as `corpus_audit_protocol`.

- [ ] **Step 1: Failing tests** (fake record store, fake executor posting crafted diagnostics, fake clock):
  - `test_eval_item_always_audited`.
  - `test_batch_probation_then_drawn_at_q`.
  - `test_pass_writes_verdict_and_pays`.
  - `test_fail_writes_verdict_strikes_and_reissues` (source sees `on_verdict(False)`).
  - `test_failed_eval_sequence_is_reissued_then_final` (with Task 5's source and `stored_job_counts(..., with_final=True)` turning final).
  - `test_unaudited_batch_sequence_passes_after_hold`.
  - `test_claim_groups_one_adapter`.
  - `test_restart_keeps_order_progress_and_pending_audits`.
  - `test_replay_item_waits_for_reveal_and_miss_is_unpaid` (fake `RevealBook`).
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement.**
- [ ] **Step 4: Run** — PASS, plus `tests/unit/test_base_market_*.py`.
- [ ] **Step 5: Commit** `feat(base_market): audit coordinator for market orders`.

### Task 7: Audit executor with adapters and routing replay

**Files:**
- Modify:
  - `reliquary/validator/corpus_audit_executor.py`: an adapter cache, `attach_lora` per item group, routing replay per item on a replay base, and a `--base-market-url` mode claiming at `/rl/internal/audit/...`.
  - `reliquary/validator/corpus_audit_protocol.py`: `AuditItem.adapter: dict | None`, `AuditItem.routing: str | None` (both optional, additive).
- Test: `tests/unit/test_corpus_audit_executor_adapters.py`

**Interfaces:**
- Consumes: Task 6 lease items; `reliquary.lora.apply.attach_lora`; plan 3's `reliquary/moe` router replay (`RouterReplay`, `decode_routing`).
- Produces:
  - **`AdapterCache(root, fetch, max_items=16)`:** `path(sha, url) -> Path` (sha verified, LRU).
  - **`_score`:** groups items by adapter. For each group it attaches (`attach_lora`), scores, then detaches. A replay-base item installs its routing in the router replay for its forward.
  - **Load tests:** `POST /admin/v1/adapters/{sha}/load-test` is called by the executor when it receives a `load_test` lease item (Task 6 issues them for `validating` adapters). The item does attach plus one forward on a 16-token prompt; ok/error goes back to the admin.

- [ ] **Step 1: Failing tests:**
  - `test_items_grouped_by_adapter_attach_detach` (fake model with named linears, fake `score_sequences`).
  - `test_adapter_cache_verifies_sha`.
  - `test_load_test_item_reports_ok_and_error`.
  - `test_routing_installed_per_item_on_replay_base` (fake replay).
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement.** **Step 4: Run** — PASS, plus `tests/unit/test_corpus_audit*.py`.
- [ ] **Step 5: Commit** `feat(audit): the audit executor scores with the sequence's adapter and routing`.

### Task 8: Audit pool demand and probation gate

**Files:**
- Modify: `reliquary/base_market/runtime.py` (signals), `reliquary/base_market/admission.py` (probation slots per coldkey, `probation_open`)
- Test: `tests/unit/test_base_market_signals.py`, `tests/unit/test_base_market_admission.py`

**Interfaces:**
- Consumes: Task 6 `backlog()`.
- Produces:
  - `GET /rl/market` gains `audit_backlog_units`, `audit_oldest_s`, `audit_cards_wanted`.
    - `audit_cards_wanted = ceil(audit units per second / CARD_UNITS_S) + 1`, with `CARD_UNITS_S` = env `RELIQUARY_AUDIT_CARD_UNITS_S`, default 40000.
    - Floor: 0 when the base serves no order task, else 1.
    - Plus 1 while `oldest_s > hold/2`.
  - `probation_open = audit_oldest_s < hold/2`.
  - `Admission` refuses a new (never-admitted) hotkey's first offer with `"probation_full"` while probation is closed or its coldkey holds 16 hotkeys in probation. `coldkey_of: Callable[[str], str | None]` is injected (the metagraph map; None → the hotkey itself).

- [ ] **Step 1: Failing tests:**
  - `test_cards_wanted_from_backlog_and_floor`.
  - `test_probation_closes_when_audit_late`.
  - `test_probation_slots_per_coldkey`.
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement.** **Step 4: Run** — PASS.
- [ ] **Step 5: Commit** `feat(base_market): audit pool demand and the probation gate`.

### Task 9: End-to-end and runbook

**Files:**
- Create: `tests/unit/test_base_market_phase2_e2e.py`, `docs/runbooks/base-market-eval-batch.md`
- Modify: `docs/runbooks/base-market-switch.md` (link)

**End-to-end test** (in-process, everything faked but the code under test):
- [ ] **Step 1: Write the test.**
  1. Upload a synthetic Qwen4-shaped adapter through the admin route; a fake executor load-tests it → `ready`.
  2. Create an eval order (8 prompts × n = 2) and a batch order (8 × 1) with that adapter on the base market.
  3. Two fake miners lease and submit; the fake executor returns passing diagnostics, except one eval sequence, which fails and is re-issued.
  4. Assert:
     - the eval job turns `final` (`stored_job_counts(..., with_final=True)`);
     - `collect_job_records` sees every prompt;
     - the batch's unaudited items pass after the hold;
     - pay documents carry each miner's own `lease_price`;
     - a delivery v3 export lists 8 batch rows.
- [ ] **Step 2: Run** — fix wiring only until PASS.
- [ ] **Step 3: Runbook** `docs/runbooks/base-market-eval-batch.md`, covering:
  - enabling a base;
  - executor flags (`--base-market-url`, executor token);
  - uploading an adapter;
  - what the console shows on refusal;
  - the GPU gate procedure: one eval and one batch on an uploaded Qwen4 adapter, 1×H200 miner + 1×H200 audit card, user go required.
- [ ] **Step 4: Run** the whole slice: `tests/unit/test_base_market_*.py tests/unit/test_adapters_*.py tests/unit/test_tinker_market_*.py tests/unit/test_corpus_audit*.py tests/unit/test_admin*.py tests/unit/test_model_registry.py` — PASS.
- [ ] **Step 5: Commit** `test(base_market): eval and batch end to end on a specialist; runbook`.

## Out of this plan

- **Platform side** (reliquary-platform):
  - renting and releasing audit cards per base from `audit_cards_wanted`;
  - the adapter upload route and console;
  - its own plan in that repo.
- **Base task as background work** (phase 2b, design section 7).
- **The GPU gate run** (needs the user's go).
