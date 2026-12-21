# LoRA Market Phase 1 (Market per Base) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One market process per base model (Qwen4-35B-A3B first) serves every Tinker order of that base. It has job classes, per-order deadline pacing, merit admission on dollar offers, and pay at each miner's own offer in work units. The managed LoRA RL loop runs through it unchanged.

**Architecture:** A new package `reliquary/base_market/` builds on the existing `tinker_market` pieces (`JobBoard`, `JobStore`, `TinkerLedger`, the miner, the signing and the routes). It does not add a second market.
- **Pure modules:** work units, scheduling and admission, each unit-tested alone.
- **One process per base:** `python -m reliquary.base_market serve` holds one board and one admission, and keeps one runtime per attached order (gateway auth, config, checkpoints, spend, settlement).
- **Routing:** the RL front already strips `/rl/<task>` and sends `x-forwarded-prefix: /rl/<task>`. The supervisor maps every Tinker task of a base to the same port, and the process reads the order from that header. Gateway pods and the LoRA loop do not change.

**Tech Stack:** Python 3.11+, Starlette/FastAPI (existing routes), SQLite (`JobStore`, `TinkerLedger`), pytest.

**Spec:** design doc https://claude.ai/artifact/4v9TdePyFkDmMoTBrFbhiD (French), sections "Le job et le bail", "Ordonnancement entre commandes", "Offres continues et stabilité", "Paie", "Passage à l'échelle", "Approches et phases" (phase 1: one queue per base, classes, merit admission, pay at the offer; the RL goes through it; gate: RL runs with no regression in throughput or admitted rate). Handoff: `~/runbooks/2026-12-18-lora-market/HANDOFF.md`. Phase 0 results: `~/rl-engine-choice/lab/results/lora-gate2/SUMMARY.md`.

## Global Constraints

- **Work units** = output tokens x f + input tokens to compute x g. f is read on the sequence's final length (prompt + output), in 4 bands with edges 8192 / 32768 / 65536. Qwen4-35B-A3B: f = 1.00 / 2.05 / 3.06 / 5.45, g = 0.076.
- **Input to compute:**
  - a one-turn job or the first turn: the whole prompt, once per job, whatever `num_samples` is;
  - a later turn with the same miner: only the new tokens;
  - a later turn with another miner: the whole context.
- **Offers** are in USD per million work units, one per (hotkey, base). An offer is valid 3600 s; miners repost every 600 s. A new price counts at the next tick, at most once per 600 s.
- **Ceiling.** Each base has a USD ceiling we set (`ceiling_usd_per_munits` in the base entry params). An offer above it is never admitted.
- **Pay** is each miner's own offer (strict pay-as-bid) on verified units only, never another miner's price. Admitted RL samples are paid even when the loop drops their group. The collector converts USD to alpha at the published rate (`usd_per_alpha` in the base entry params).
- **Classes:** `pressed` (RL samples, later turns of an episode) > `elastic` (eval, batch, first turns) > `background` (base task).
  - Background uses only the free space left after client jobs, at most 25 % of it while the client queue is not empty.
  - An elastic job waiting longer than 600 s ranks as pressed.
- **Ticks and liveness** (job classes are set by the market from the source route, never read from a job body; in phase 1 the only source is the RL gateway, so every job is `pressed`):
  - The admission tick is 30 s.
  - A miner with no market contact for 60 s is down: its leases go back to the queue and count as lapses.
  - No lease is ever taken back from a miner that is still alive.
- **Stability:**
  - An allocation drops by at most 10 % per 300 s, with a 10 % dead band (`corpus.contract_demand.Limiter` defaults).
  - The last admitted miner is cut only if the cheaper ones cover demand x 1.15 without it.
- **Fields stay additive.** An old miner (no free space, no USD offer) keeps leasing under today's rule (`LEASE_MAX_SAMPLES`). It is served at the ceiling until the base's `compat_until` timestamp, then refused with `no_offer`.
- **Shared files.** The Qwen4 session's plan 3 (branch `docs/qwen4-moe-routing-audit`, commit `2506c623`) adds routing fields to `tinker_market/jobs.py`, `miner.py` and `signing.py`. This plan adds different fields to the same files. Keep both sets independent. If plan 3 lands first, rebase onto it. Never rename its fields.
- **Repo rules.**
  - English only, short comments.
  - No results, goldens or bench JSON committed.
  - Docs give no pricing rationale.
- **Tests:** `/home/ubuntu/Catalyst-speed/.venv/bin/python -m pytest <files> -q -p no:cacheprovider`, `-n 2` at most.

## Defaults for the design's open questions (rulings; change by config, not code)

- **Ceiling:** a per-base param we set. It starts at the per-order Tinker ceiling converted to USD.
- **Trust ramp:**
  - a new (hotkey, base) starts with 20 000 units in flight;
  - each verified delivery grows its allowance x1.2, up to 4 x its measured in-flight units;
  - a confirmed failure resets it to the start.
- **Eval audit rate and affinity window:** phases 2 and 3, not used here.

## Review Focus

- **Order detached mid-flight.** An order's registry entry ends while its jobs are queued or leased. Its queued jobs fail with `order_closed`. Its leased jobs still accept submissions and are paid. Its gateway routes answer 404 afterwards. Test `test_detached_order_fails_queued_keeps_leased` (Task 6).
- **Restart with several orders.** Jobs, leases, each order's deliveries and the admission state survive a restart. A gap longer than `DOWNTIME_GAP_S` is ours, and no miner is charged for it. Test `test_restart_keeps_orders_jobs_and_offers` (Task 6).
- **Demand above supply.** Every offer at or under the ceiling is admitted, each paid its own offer. Test `test_all_admitted_when_demand_exceeds_supply` (Task 4).
- **Old miner on the new market.** A lease without `free_tokens` and an ask without `usd_per_munits` still work until `compat_until`, then get `no_offer`. Test `test_old_miner_compat_then_no_offer` (Task 7).
- **One miner leasing through several task URLs.** It must not get double allocation: admission is per (hotkey, base), not per URL. Test `test_allocation_is_per_base_not_per_task_url` (Task 6).

---

### Task 1: Work units and the factor table

**Files:**
- Create: `reliquary/base_market/__init__.py` (empty), `reliquary/base_market/work.py`
- Modify: `reliquary/models/spec.py` (new frozen dataclass `MarketFactors(edges: tuple[int, ...], f: tuple[float, ...], g: float)`, and an optional `Family.market_factors: MarketFactors | None = None`), `reliquary/models/families.py` (Qwen4 family: `MarketFactors((8192, 32768, 65536), (1.00, 2.05, 3.06, 5.45), 0.076)`), `reliquary/models/registry.py` (validation: `len(f) == len(edges) + 1`, edges strictly increasing, all > 0)
- Test: `tests/unit/test_base_market_work.py`, `tests/unit/test_model_registry.py`

**Interfaces:**
- Produces:
  - `band_factor(t: MarketFactors, final_len: int) -> float`;
  - `input_to_compute(prompt_len: int, *, turn: int, prev_miner: str | None, miner: str, prev_context_len: int) -> int`. Turn 0 → `prompt_len`. Same miner → `prompt_len - prev_context_len`. Otherwise → `prompt_len`.
  - `sequence_units(t: MarketFactors, prompt_len: int, output_len: int) -> float`, which is `output_len * band_factor(t, prompt_len + output_len)`;
  - `job_units(t: MarketFactors, prompt_len: int, output_lens: list[int], input_tokens: int) -> list[float]`: per-sequence units, with `input_tokens * g` added to sequence 0 only (once per job);
  - `expected_units(t, prompt_len, max_tokens, num_samples, input_tokens) -> float`: the worst case, for admission and lease length.

- [ ] **Step 1: Failing tests:**
```python
Q4 = MarketFactors((8192, 32768, 65536), (1.00, 2.05, 3.06, 5.45), 0.076)
def test_band_edges_are_inclusive(): assert band_factor(Q4, 8192) == 1.00 and band_factor(Q4, 8193) == 2.05 and band_factor(Q4, 65537) == 5.45
def test_input_counted_once_per_job(): assert job_units(Q4, 1000, [500] * 8, 1000) == [500 + 76.0] + [500.0] * 7
def test_handoff_example_first_turn(): assert sum(job_units(Q4, 50_000, [1000], 50_000)) == 1000 * 3.06 + 50_000 * 0.076
def test_later_turn_same_miner_counts_new_tokens(): assert input_to_compute(53_000, turn=1, prev_miner="a", miner="a", prev_context_len=51_000) == 2000
def test_later_turn_other_miner_counts_all(): assert input_to_compute(53_000, turn=1, prev_miner="a", miner="b", prev_context_len=51_000) == 53_000
def test_registry_refuses_bad_factor_table(): ...   # len(f) != len(edges)+1 -> ValueError
```
- [ ] **Step 2: Run** `... -m pytest tests/unit/test_base_market_work.py tests/unit/test_model_registry.py -q -p no:cacheprovider`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement.** Use `bisect` for the band, with an edge belonging to the lower band.
- [ ] **Step 4: Run** again. Expected: PASS.
- [ ] **Step 5: Commit** `feat(base_market): work units and the per-base factor table`.

### Task 2: Job and lease shape on the board

**Files:**
- Modify: `reliquary/tinker_market/jobs.py`, `reliquary/tinker_market/store.py` (`_job_body` / `_job_of` carry the new fields, old rows read with defaults)
- Test: `tests/unit/test_tinker_market_jobs.py` (extend), `tests/unit/test_tinker_market_store.py` (extend)

**Interfaces:**
- Consumes: Task 1 `expected_units`.
- Produces:
  - **New `SampleJob` fields** (defaults keep today's behaviour):
    - `order_id: str = ""`;
    - `job_class: str = "pressed"` (one of `CLASSES = ("pressed", "elastic", "background")`);
    - `episode_id: str = ""`, `turn: int = 0`, `prev_miner: str | None = None`, `prev_context_len: int = 0`;
    - `units: float = 0.0` (expected units, set by the board at submit when it has a factor table).
  - **`JobBoard.__init__`** gains `factors: MarketFactors | None = None` and `rank: Callable[[list[SampleJob], str, set[str], float], list[SampleJob]] | None = None` (Task 3 plugs in here). None means today's order: held adapters first, then oldest.
  - **`JobBoard.lease`** gains keywords `free_tokens: int | None = None` and `max_context: int | None = None`.
    - With `free_tokens`, a job is given only if `len(prompt_tokens) + max_tokens * num_samples` fits in the space left, and `LEASE_MAX_SAMPLES` does not apply.
    - `max_context` skips jobs whose `len(prompt_tokens) + max_tokens` exceeds it.
  - **Lease length:** `lease_s + len(prompt_tokens) / PREFILL_FLOOR_TOK_S + max_tokens / LEASE_TOKENS_PER_S`, with `PREFILL_FLOOR_TOK_S = 2000.0`. Ruling: phase 1 sizes leases by the job only. Shortening by the miner's measured speed waits for the proof of tokens (phase 3), and the 60 s liveness rule covers dead miners.
  - **Liveness:**
    - `JobBoard.note_contact(miner: str, now: float)` is called by every signed miner route.
    - `sweep` returns to the queue the leases of any miner silent for `MINER_SILENT_S = 60.0`, as lapses. The one exception: the silence overlaps our downtime (the existing `free_expiry` rule).
    - The rule applies only to miners that heartbeat: those whose last lease call carried `free_tokens` (the Task 7 release). Today's miner stops calling while its batch is full, so it keeps today's per-lease expiry only.

- [ ] **Step 1: Failing tests:**
  - `test_lease_fits_free_tokens`: jobs of 10k and 30k tokens, `free_tokens=35_000`, returns only the first one that fits, then the next smaller.
  - `test_lease_skips_jobs_over_max_context`.
  - `test_old_lease_call_keeps_max_samples_rule`.
  - `test_silent_miner_leases_requeue_after_60s`: the miner is added to `refused_by`, and `attempts` counts.
  - `test_silence_during_our_downtime_is_free`.
  - `test_store_round_trips_new_fields_and_reads_old_rows`.
- [ ] **Step 2: Run** `... tests/unit/test_tinker_market_jobs.py tests/unit/test_tinker_market_store.py`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement.** Keep `lease_view` additive: add `order_id`, `job_class`, `episode_id`, `turn`.
- [ ] **Step 4: Run.** Expected: PASS, and all existing `tests/unit/test_tinker_market_*.py` PASS.
- [ ] **Step 5: Commit** `feat(tinker_market): job class, order, episode and free-space leasing on the board`.

### Task 3: Scheduler across orders

**Files:**
- Create: `reliquary/base_market/schedule.py`
- Test: `tests/unit/test_base_market_schedule.py`

**Interfaces:**
- Consumes: Task 2 `SampleJob` fields.
- Produces:
  - `@dataclass OrderPace(order_id: str, remaining_units: float, deadline_at: float, served_units_s: float = 0.0)`.
  - `floors(orders: Mapping[str, OrderPace], now: float) -> dict[str, float]`, which is `remaining / max(MIN_TIME_LEFT_S, deadline - now)`, with `MIN_TIME_LEFT_S = 60`.
  - `Scheduler(orders_view: Callable[[], Mapping[str, OrderPace]], *, starve_s: float = 600.0, background_share: float = 0.25, clock)`.
  - `__call__(free: list[SampleJob], miner: str, held_adapters: set[str], free_tokens: float | None) -> list[SampleJob]`, the ranker plugged into `JobBoard(rank=...)`.
- **Order of the ranking:**
  1. Class: `pressed`, then `elastic`, with an elastic job older than `starve_s` counting as pressed.
  2. Within a class, orders whose `served_units_s` is under their floor come first, the furthest under first. The others follow, the smallest `remaining_units` first (the surplus goes to the order closest to done).
  3. Then a job whose adapter is held by the miner (or whose `prev_miner == miner`).
  4. Then the oldest.
  5. Background jobs come last. While any client job is queued, background is cut to `background_share * free_tokens`.
- **`served_units_s`** comes from the market runtime (Task 6): the EMA over 300 s of the units each order received.

- [ ] **Step 1: Failing tests:**
  - `test_pressed_before_elastic`.
  - `test_starved_elastic_ranks_as_pressed`.
  - `test_order_under_floor_first`: order A behind its floor beats order B ahead, whatever their age.
  - `test_surplus_to_closest_to_done`.
  - `test_locality_breaks_ties`.
  - `test_background_last_and_capped_while_clients_wait`.
  - `test_floor_uses_min_time_left_past_deadline`.
- [ ] **Step 2: Run.** Expected: FAIL (module missing).
- [ ] **Step 3: Implement.** Use a sort key tuple, plus a running token budget for the background cap.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `feat(base_market): class, deadline-floor and locality scheduling across orders`.

### Task 4: USD offers and merit admission

**Files:**
- Create: `reliquary/base_market/admission.py`, `reliquary/base_market/trust.py`
- Test: `tests/unit/test_base_market_admission.py`, `tests/unit/test_base_market_trust.py`

**Interfaces:**
- Consumes:
  - `corpus.contract_demand.Limiter(fraction=0.10, step_seconds=300, dead_band=0.10)`;
  - `corpus.miner_standing.Standing.reliability(op)` and `operator_id(hotkey, coldkey_of)`, injected as `reliability: Callable[[str], float]`, which returns a value in [0, 1] for a hotkey.
- Produces:
  - **`trust.TrustRamp(start_units=20_000.0, growth=1.2, max_over_measured=4.0)`** with:
    - `allowance(hk, measured_inflight: float) -> float`;
    - `verified(hk)`;
    - `failed(hk)`;
    - `snapshot() -> dict`, `restore(d)`.
  - **`admission.Offer(hotkey: str, usd_per_munits: float, posted_at: float)`.**
  - **`Admission(*, ceiling_usd: float, reliability, trust: TrustRamp, margin: float = 0.15, offer_ttl_s: float = 3600.0, reprice_s: float = 600.0, clock)`** with:
    - `post(hotkey, usd_per_munits) -> str | None`: refusals `"over_ceiling"` and `"repriced_too_soon"`. A repost at the same price only refreshes `posted_at`.
    - `tick(demand_units_s: float, measured_units_s: Mapping[str, float], inflight: Mapping[str, float]) -> None`.
    - `allowance(hk) -> float`: units in flight; 0 when not admitted.
    - `offer_of(hk) -> float | None`.
    - `refusal(hk) -> dict`: `{"error": "not_admitted", "cutoff_usd_per_munits": ...}` or `{"error": "no_offer"}`.
    - `view() -> dict`: cutoff, ceiling, admitted count, probation open.
    - `snapshot()` and `restore()`.
- **The tick, in order:**
  1. Drop expired offers.
  2. Rank live offers by adjusted price `usd * (2 - reliability(hk))`.
  3. Admit cheapest first, each for `min(measured_units_s, trust)` (a hotkey with no measure gets its trust start), until the admitted sum is at least `demand * (1 + margin)`.
  4. Hysteresis: the previous last admitted stays unless the admitted set without it already covers `demand * (1 + margin)`.
  5. Each admitted allowance goes through its own `Limiter` when it drops.
  6. When demand is at least the sum of all live offers, everyone under the ceiling is admitted.

- [ ] **Step 1: Failing tests:**
  - `test_over_ceiling_refused`.
  - `test_cheapest_admitted_until_demand_plus_margin`.
  - `test_reliability_reorders_offers`.
  - `test_all_admitted_when_demand_exceeds_supply`.
  - `test_last_admitted_kept_by_hysteresis`.
  - `test_allowance_drop_is_bounded_per_step`.
  - `test_new_hotkey_starts_at_trust_start_and_grows_on_verified`.
  - `test_failure_resets_trust`.
  - `test_reprice_limited_to_once_per_600s`.
  - `test_expired_offer_not_admitted`.
  - `test_refusal_names_cutoff_price`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `feat(base_market): USD offers, merit admission, trust ramp and bounded allocation changes`.

### Task 5: Pay at the offer, in work units

**Files:**
- Modify: `reliquary/tinker_market/ledger.py`, `reliquary/validator/corpus_period_settlement.py` (constructor keyword `pay_as_bid: bool = False`: when true, `pays_as_bid(period)` is true for every period and the budget is the priced sum, bounded by the ceiling x units), `reliquary/corpus/token_auction.py` (only if a USD-to-share helper is missing; otherwise use `AuctionParams.share_of`)
- Create: `reliquary/base_market/pay.py`
- Test: `tests/unit/test_tinker_market_ledger.py` (extend), `tests/unit/test_corpus_period_settlement.py` (extend), `tests/unit/test_base_market_pay.py`

**Interfaces:**
- Consumes: Task 1 `job_units`; Task 4 `Admission.offer_of`.
- Produces:
  - **`TinkerLedger.deliver`** gains `units: Iterable[float] | None = None` and `order_id: str = ""`. New columns `units REAL` and `order_id TEXT`, added by migration as today's `price` column is.
  - **`TinkerLedger.intake(..., pay_admitted: bool = False)`:**
    - With `pay_admitted`, every admitted sample is paid, whatever its `paid` flag (a dropped group is still paid).
    - Each paid document carries `token_count = round(sum units)` and `lease_price` = the highest share-per-unit of its samples (as today with tokens). Its documents are split by `order_id`, one outbox row per (miner, order).
    - `flush` writes each row to its own order's job id.
  - **`pay.usd_to_share(usd_per_munits: float, *, usd_per_alpha: float, miner_alpha_per_period: float) -> float`:** the pool share per unit, which is `usd_per_munits / 1e6 / usd_per_alpha / miner_alpha_per_period`.
  - **`pay.lease_terms(admission, hk, *, usd_per_alpha, miner_alpha_per_period, compat: bool) -> tuple[float, float]`:** `(share_per_unit, usd_per_munits)` at lease time. A compat hotkey before `compat_until` gets the ceiling.

- [ ] **Step 1: Failing tests:**
  - `test_dropped_but_admitted_sample_is_paid`.
  - `test_refused_sample_unpaid`.
  - `test_paid_doc_counts_units_not_tokens`.
  - `test_docs_split_per_order_and_flushed_to_each_job`.
  - `test_usd_to_share_round_trip`: a share converted back to USD equals the offer within 1e-9.
  - `test_settler_pay_as_bid_pays_each_own_offer`: two miners at different prices; each reward equals `units x own lease_price`; no burn beyond unverified.
  - `test_settler_default_unchanged` (the existing tests keep passing).
- [ ] **Step 2: Run.** Expected: the new tests FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the three test files plus `tests/unit/test_corpus_settlement.py`. Expected: PASS.
- [ ] **Step 5: Commit** `feat(base_market): pay each miner its own USD offer on verified work units`.

### Task 6: The per-base market process

**Files:**
- Create: `reliquary/base_market/__main__.py` (`serve`), `reliquary/base_market/runtime.py`, `reliquary/base_market/routes.py`
- Modify: `reliquary/validator/rl_supervisor.py` (Tinker entries of one (model_id, revision) share one spawned process and one port in the map file; the process stops when no entry of that base is active), `reliquary/tinker_market/task.py` (new `base_market_command(controller_command, *, model_id, revision, port, state_dir) -> list[str]`)
- Test: `tests/unit/test_base_market_runtime.py`, `tests/unit/test_base_market_routes.py`, `tests/unit/test_rl_supervisor.py` (extend)

**Interfaces:**
- Consumes: Tasks 2-5, plus the existing `tinker_market.__main__.Pay`, `OrderCheckpoints`, the spend publisher, `executor_trainer_auth`, and `routes.build_router` pieces.
- Produces:
  - **`runtime.OrderRuntime`** per attached task: `Pay`, checkpoints, spend publisher, config (`task_id`, `model_id`, `max_lora_rank`, `eos_token_id`, `api_key_sha256s`, `stopped`), and `pace: OrderPace`.
    - `remaining_units` = the order's `max_tokens` budget, converted to units at f=1, minus delivered units.
    - `deadline_at` comes from `training_order`.
  - **`runtime.BaseMarket(model_id, revision, *, registry_reader, state_dir, clock)`:**
    - `refresh()`, every 60 s: attaches new Tinker entries of the base, detaches ended ones. A detached order's queued jobs fail with `order_closed`; its leased jobs still accept submissions.
    - `order_of(request) -> OrderRuntime`: reads `x-forwarded-prefix` (`/rl/<task>`) and answers 404 for an unknown task.
    - `tick()`, every 30 s: updates the paces, then runs `Admission.tick` with the demand (the sum of order floors, plus the queued units divided by `DRAIN_S = 600`) and the measured units/s per hotkey (an EMA over 300 s of verified-delivered units).
  - **`routes.build_base_router(market) -> APIRouter`:**
    - The gateway routes are the same paths as `tinker_market.routes` (`/rl/trainer/tinker/*`), resolved to the order by `order_of`. Jobs submitted get `order_id=task` and `job_class="pressed"`.
    - The miner routes `/rl/tinker/lease|submit|ask` are shared by all orders. `ask` takes `usd_per_munits` (Task 7); `lease` takes `free_tokens` and `max_context`.
    - `GET /rl/auction` adds `"base": "<model_id>@<revision>"`.
    - Admission is checked per hotkey against `Admission.allowance`, as the summed `units` of its leased jobs plus the new job.

- [ ] **Step 1: Failing tests:**
  - `test_two_orders_share_one_board`.
  - `test_gateway_route_resolves_order_from_forwarded_prefix`.
  - `test_unknown_task_prefix_is_404`.
  - `test_detached_order_fails_queued_keeps_leased`.
  - `test_restart_keeps_orders_jobs_and_offers`.
  - `test_allocation_is_per_base_not_per_task_url`.
  - `test_supervisor_maps_tasks_of_one_base_to_one_port`.
  - `test_supervisor_stops_base_process_when_no_task_left`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.** Reuse `tinker_market.__main__` helpers by import; do not copy them. Move a helper into a shared module only if `__main__` keeps importing it from there too.
- [ ] **Step 4: Run** the new tests and all `tests/unit/test_tinker_market_*.py`. Expected: PASS.
- [ ] **Step 5: Commit** `feat(base_market): one market process per base, orders attached from the registry`.

### Task 7: Miner release: free space, USD offers, one market per base

**Files:**
- Modify: `reliquary/tinker_market/miner.py` (lease sends `free_tokens` and `max_context`; `fill` calls the market every `HEARTBEAT_S = 15.0` even when its batch is full, as a lease with `max_jobs=0` that only refreshes its contact and its free space; `post_asks` posts `usd_per_munits`; a `not_admitted` refusal is logged with its cutoff and the miner backs off 30 s), `reliquary/tinker_market/signing.py` (`build_lease_binding` and `build_ask_binding` gain the new fields, kept out of the digest when absent), `reliquary/tinker_market/follow.py` (`tinker_markets` dedupes rows by `auction.base`: one URL per base), `reliquary/miner/vllm_generation.py` (`VLLMRolloutGenerator.free_tokens() -> int | None` from the engine's KV usage; None when the engine does not expose it), `reliquary/cli/main.py` `mine_tinker` (`--usd-per-munits`, `--max-context`)
- Test: `tests/unit/test_tinker_market_miner.py`, `tests/unit/test_tinker_market_signing.py`, `tests/unit/test_tinker_market_follow.py`

**Interfaces:**
- Consumes: Task 6 routes and `"base"` in the auction view.
- Produces: the miner's lease body `{..., "free_tokens"?: int, "max_context"?: int}` and ask body `{..., "usd_per_munits"?: float}`.
- On the market side, `compat_until` (base entry param): before it, a lease without an offer is served at the ceiling; after it, refused with `no_offer`.
- **Engine LoRA rank on Qwen4.**
  - `vllm_max_lora_rank(model_dir, max_lora_rank, *, published_vllm_form: bool = False)` returns the declared rank, without the x3, when `published_vllm_form` is true.
  - It is true for families with the new `Family.lora_published_vllm_form = True` (set for Qwen4 in `models/families.py`). Their adapters reach the miner already in vLLM form (`in_proj_qkv` and the other projections as their own keys, as phase 0 served them at rank 32). The miner then skips `to_vllm_form`.
  - The board refuses at submit a job whose `adapter.rank` exceeds the base's `max_lora_rank`.
  - The miner's default is `max_loras = 8`. Measured on an H200: with rank 128 and 8 slots, the qwen4 engine runs out of memory at startup in the fused-MoE LoRA buffers; with rank 32, it starts.

- [ ] **Step 1: Failing tests:**
  - `test_lease_body_carries_free_tokens_when_known`.
  - `test_full_miner_still_heartbeats_every_15s`.
  - `test_old_miner_without_heartbeat_keeps_per_lease_expiry` (board side).
  - `test_ask_posts_usd_offer`.
  - `test_old_binding_digest_unchanged_without_new_fields`.
  - `test_follow_keeps_one_url_per_base`.
  - `test_not_admitted_backs_off_and_logs_cutoff`.
  - `test_old_miner_compat_then_no_offer` (market side, with a fake clock across `compat_until`).
  - `test_qwen4_engine_rank_is_declared_rank` (a config with `linear_attention` and `published_vllm_form=True` returns 32 for 32; without the flag, 128 as today).
  - `test_board_refuses_adapter_rank_over_base_max`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** all `tests/unit/test_tinker_market_*.py` and `tests/unit/test_base_market_*.py`. Expected: PASS.
- [ ] **Step 5: Commit** `feat(miner): free-space leases, USD offers, one market per base`.

### Task 8: Published signals and the intake quote

**Files:**
- Modify: `reliquary/base_market/routes.py`, `reliquary/base_market/runtime.py`
- Test: `tests/unit/test_base_market_signals.py`

**Interfaces:**
- Consumes: Tasks 3, 4, 6.
- Produces:
  - **`GET /rl/market`** (public, cached 60 s) returns:
    - `queued_units` by class;
    - `committed` (per order: `remaining_units`, `deadline_at`);
    - `fleet_units_s` (the sum of measured);
    - `cutoff_usd_per_munits` and `ceiling_usd_per_munits`;
    - `probation_open` (true while audit capacity is unknown; phase 2 wires the audit pool).
  - **`runtime.quote(units: float, job_class: str) -> float`:** seconds until done, which is `(committed units of the same or higher class + units) / max(fleet_units_s, 1)`. It is exposed on the admin-facing `GET /rl/trainer/tinker/quote?units=&class=` (bearer).

- [ ] **Step 1: Failing tests:**
  - `test_signals_shape_and_class_split`.
  - `test_quote_counts_same_and_higher_class_only`.
  - `test_quote_with_empty_fleet_is_finite`.
- [ ] **Step 2: Run.** Expected: FAIL. **Step 3: Implement.** **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `feat(base_market): published per-base signals and the intake quote`.

### Task 9: End-to-end test and switch-over

**Files:**
- Create: `tests/unit/test_base_market_e2e.py`, `docs/runbooks/base-market-switch.md`
- Modify: `reliquary/base_market/__main__.py` (pay mode env `RELIQUARY_BASE_MARKET_PAY` = `shadow` (default; pay computed and logged, settlement as today's per-order market) or `on`)

**Interfaces:**
- Consumes: everything above.

- [ ] **Step 1: Failing e2e test** (in-process app, a fake clock, two fake gateways for two orders, three fake miners at USD offers 0.20 / 0.30 / 0.60 with ceiling 0.50):
  - the 0.60 miner is never admitted;
  - the order behind its floor is served first;
  - after verdicts, each order's verdict documents pay each miner `units x own share` (pay mode `on`);
  - a miner silent for 60 s loses its leases to another miner;
  - in `shadow`, the documents are the same as the per-order market's.
- [ ] **Step 2: Run.** Expected: FAIL until the wiring is complete; fix wiring only, not the tested values.
- [ ] **Step 3: Write `docs/runbooks/base-market-switch.md`.** It covers:
  - setting the base entry params (`ceiling_usd_per_munits`, `usd_per_alpha`, `compat_until`);
  - deploying in `shadow`;
  - announcing the miner release;
  - switching to `on` after `compat_until`;
  - rolling back (env back to `shadow`; the per-order market command stays available until phase 4).
- [ ] **Step 4: Run** the whole suite slice: `... tests/unit/test_base_market_*.py tests/unit/test_tinker_market_*.py tests/unit/test_corpus_period_settlement.py tests/unit/test_corpus_settlement.py tests/unit/test_rl_supervisor.py tests/unit/test_model_registry.py`. Expected: PASS.
- [ ] **Step 5: Commit** `test(base_market): end-to-end market per base; switch-over runbook`.
- [ ] **Step 6 (ops, user go required): the phase 1 gate.** Run one managed LoRA RL order on staging through the base market in `shadow`, then in `on`, next to the same order on the per-order market. Gate: sample throughput and admitted rate are no lower than the per-order market's (within noise over 1 h). Results go to `~/rl-engine-choice/lab/results/base-market-gate/`, not the repo.

## Out of this plan (later phases or other sessions)

- **Phase 2:** eval/batch source, adapter registry and CDN, per-base audit cards with `attach_lora`, the background base-task source.
- **Phase 3:** agentic orchestrator, turn affinity window, proof of tokens on request and resume after proven tokens.
- **Qwen4 session plan 3:** routing commitment and reveal fields.
- **Plan 4:** routing replay in the Miles forward.
- **Miles fork:** the gateway marks dropped-but-verified samples `admitted` (until then they stay unpaid, as today).
