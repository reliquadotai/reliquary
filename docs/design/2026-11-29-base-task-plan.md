# Base Task Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A permanent, zero-price `base` order that generates distillation data on Qwen3.8-27B FP8 whenever miners
have nothing better, plus (Part B, later) the fixed 10 % emission share split by tokens (plain token count since ruling R34).

**Architecture:** Part A adds a third pricing mode, `base`, beside `auction` and `contract`. A `BaseOrder` class has
the same duck-typed interface as `TokenAuction`/`OrderContracts`. Base leases can be dropped for free, are paced on
the audit backlog, and are refused to coldkeys a contract still needs. Its prompts are eval-set shards built by a
stock tool. Part B adds the 10 % term to the weight setter. It is built later on grizz's J+2 branches.

**Tech Stack:** Python 3.12, pytest, vLLM (miner side), existing eval-set format (`reliquary/eval/prompt_source.py`).

**Spec:** `docs/design/2026-11-29-base-task-design.md`

## Global Constraints

- Branch `feat/base-task` (off `feat/order-contracts`). Never push. Repo artifacts in English, short comments.
- Registry `pricing: "base"`; a base order has cap 0 and no price params.
- Teacher: Qwen3.8-27B, official FP8 checkpoint, pinned by repo + revision + sha256 like any job.
- Sampling: temperature 0.6, top_p 0.95, `max_new_tokens` 16384, thinking effort medium, forced draw.
- `slots_per_prompt`: 4 on verifiable shards, 1 on the others.
- Lease time: the existing `lease_seconds(job)` (≈ 300 + 16384/10 s).
- Dropping a base lease: no lapse charge, no `_unused` entry, no `on_unused` call, no reliability effect.
- Audit share: per-coldkey `Standing.q` with order_q floor `Q_MIN = 0.02`. New coldkeys at q = 1, the existing 16-slot cap.
- Refusal string for a coldkey a contract still needs: `contracted_elsewhere`.
- Base work feeds the clean audited tokens behind `q_i` only, never `committed`/`delivered`, `cap_slots` or `held_i`.
- Prompt shards: ≤ 200,000 prompts each, eval-set format, `prompt_source` = `eval-set:<set_id>:<n>:<sha256>`.
- Excluded sources: MegaScience, SCP-116K, APIGen-MT, xLAM-60k, LMSYS-Chat-1M, Tulu 3 non-commercial subsets, the lmsys-derived part of Nemotron v1 chat.
- Auction and contract jobs behave exactly as before. The only exception is the additive `tokens_by_hotkey` archive key (Task 5).

## Review Focus

1. A miner that wins a contract while holding 64 live base leases: they drop at no cost, and its next base lease request is refused `contracted_elsewhere` (Task 3).
2. A restart of the control with base leases in flight: leases restored, none charged, pacing resumes from the backlog (Tasks 1–2).
3. A base shard is exhausted mid-epoch: the job ends cleanly and the next shard's job can start with no duplicate prompt (Tasks 6, 8).
4. An audit card down for an hour: no base lease is charged, pacing falls to the floor, and records wait (Tasks 1, 4).
5. A coldkey with two hotkeys, one contracted and short of its rate, the other on base: the second is refused (Task 3).

---

## Part A — the base order (now)

### Task 1: Pricing mode `base` and `BaseOrder`

**Files:**
- Create: `reliquary/corpus/base_order.py`
- Modify: `reliquary/corpus/token_auction.py` (`PRICING_*`, `pricing_mode`, `job_auction`), registry param validation (wherever `PRICING_MODES` is checked when a task is written)
- Test: `tests/unit/test_base_order.py`

**Interfaces:**
- Produces: `PRICING_BASE = "base"`; `class BaseOrder` with the methods `corpus_service` calls on any auction:
  `admit(hotkey) -> Terms | str`, `lease_seconds(hotkey, default, held=0) -> float` (returns `default`),
  `observe_delivery(...)`, `lease_ended(...)` (no-op), `take_debit(hotkey, value) -> 0.0`, `refund_debit` (no-op),
  `observe_tokens(n)`, `debt_alpha -> 0.0`, `bind_holdings(fn)`, `merit() -> False`, `measures() -> True`,
  `bind_merit(**kw)`, `note_progress`, `note_request`, `swaps -> False`, `set_aside`, `unreserve`,
  `view(hotkey=None, *, own=True) -> dict` (with `"pricing": "base"`, `"live_leases"`, `"target_leases"`),
  `snapshot()/restore()`, `state_path`, `end()`.
- `job_auction(...)` returns a `BaseOrder` when `pricing_mode(params) == PRICING_BASE`. It takes `standing`, `coldkey_of`
  and `order_q` the same way as the contract branch, plus `backlog`.

- [ ] **Step 1: Write the failing tests**

```python
def test_registry_refuses_base_with_cap_or_price():
    # through the registry's existing pricing check (where PRICING_MODES is validated on a task write)
    with pytest.raises(ValueError):
        check_task_params({"pricing": "base", "cap": 0.05})
    with pytest.raises(ValueError):
        check_task_params({"pricing": "base", "max_price_alpha_per_mtoken": 1.0})

def test_base_admit_pays_nothing_and_carries_q():
    order = make_base_order(standing=fresh_standing())
    terms = order.admit("hk-new")
    assert terms.price == 0.0 and terms.q == 1.0          # new coldkey: full audit

def test_base_paces_on_audit_backlog():
    backlog = [0]
    order = make_base_order(backlog=lambda: backlog[0], initial_leases=32, backlog_low=100, backlog_high=1000)
    assert order.view()["target_leases"] == 32
    backlog[0] = 5000; clock.advance(300); order.tick()
    assert order.view()["target_leases"] == 28            # over high: down at most 10 % per 5 min

def test_base_shares_scarce_leases_per_coldkey():
    order = make_base_order(initial_leases=4, coldkey_of={"a1": "A", "a2": "A", "b1": "B"}.get)
    held = {"a1": 2, "a2": 0, "b1": 0}; order.bind_holdings(lambda: held)
    assert isinstance(order.admit("a2"), str)             # coldkey A already holds half
    assert not isinstance(order.admit("b1"), str)

def test_base_end_and_restore_round_trip(tmp_path): ...
```

- [ ] **Step 2: Run** `pytest tests/unit/test_base_order.py -q`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement `BaseOrder` in `reliquary/corpus/base_order.py`.** Steering reuses the auction's
  `INITIAL_LEASES_PARAM`/`BACKLOG_LOW_PARAM`/`BACKLOG_HIGH_PARAM`. The target moves by at most 10 % per 5 min, with
  a ±10 % dead band, as in the contracts spec. A `None` backlog (no audit card reachable) drops the target to the
  floor of 1 lease per coldkey. When live leases reach the target, each coldkey may hold at most
  `ceil(target / active_coldkeys)`. Terms carry `price=0.0` and `q=lease_q(standing, op, hotkey, order_q, None)`.
  State is saved under `state_path` like `TokenAuction`.
- [ ] **Step 4: Run** the same tests. Expected: PASS.
- [ ] **Step 5: Commit** `feat(base): pricing mode base and BaseOrder`

### Task 2: Base leases drop for free

**Files:**
- Modify: `reliquary/corpus/draw_leases.py` (`DrawLeases.__init__`, `expire`, `release`), `reliquary/validator/corpus_service.py` (`_leases`)
- Test: `tests/unit/test_base_leases.py`

**Interfaces:**
- Produces: `DrawLeases(..., free_drops: bool = False)`. When true, an expired or released lease is dropped and
  logged `"dropped free"`. It never enters `_unused` or `_lapsed` and never calls `on_unused` or `on_lapse`.
  `_leases(job)` passes `free_drops=True` and `limit_per_hotkey=True` for a `BaseOrder`, with no `on_unused`.

- [ ] **Step 1: Write the failing tests**

```python
def test_base_lease_expiry_is_free():
    calls = []
    book = DrawLeases(job(), free_drops=True, on_unused=lambda l, h: calls.append(l), clock=clock)
    lease = book.grant("hk", free_slots)[0]; clock.advance(book.seconds + 1); book.expire()
    assert calls == [] and book.unused_count("hk") == 0 and book.capacity("hk") == MAX_LEASES_PER_HOTKEY

def test_base_lease_release_is_free_and_slot_reopens(): ...
def test_auction_book_unchanged_when_free_drops_false(): ...   # same _unused / on_unused as base commit
def test_restart_restores_base_leases_uncharged(tmp_path): ...  # Review Focus 2
```

- [ ] **Step 2: Run** `pytest tests/unit/test_base_leases.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement** the flag in `DrawLeases`, and pick it in `_leases` by `isinstance(auction, BaseOrder)`.
- [ ] **Step 4: Run** the new tests plus `pytest tests/unit/test_draw_leases*.py -q`. Expected: PASS.
- [ ] **Step 5: Commit** `feat(base): base leases drop for free`

### Task 3: Contracts first (`contracted_elsewhere`)

**Files:**
- Modify: `reliquary/corpus/miner_standing.py` (`Standing`), `reliquary/corpus/order_contracts.py` (`_check_rates`), `reliquary/corpus/base_order.py` (`admit`)
- Test: `tests/unit/test_base_priority.py`

**Interfaces:**
- Produces: `Standing.mark_short(op: str, until: float) -> None` and `Standing.short(op: str, now: float | None = None) -> bool`.
  Both are persisted in standing.json, so they hold across processes. `OrderContracts._check_rates` marks the
  operator short for `DISAPPEAR_SECONDS` while any of its live contracts delivers under its contracted rate, and
  clears the mark when the rate recovers.
  `BaseOrder.admit` refuses `"contracted_elsewhere"` when `standing.short(op)` is true, or when the hotkey's
  reserved slots (`standing.held(market=*, hotkey=hk)`, summed over markets) plus its live base leases reach its
  largest declared standing capacity. A hotkey with no standing offer is limited only by `MAX_LEASES_PER_HOTKEY`.

- [ ] **Step 1: Write the failing tests**

```python
def test_short_coldkey_refused_on_every_hotkey():          # Review Focus 5
    st = fresh_standing(); st.mark_short("coldkey:A", until=now + 900)
    order = make_base_order(standing=st, coldkey_of={"a1": "A", "a2": "A"}.get)
    assert order.admit("a2") == "contracted_elsewhere"

def test_capacity_left_after_contract_slots(): ...
def test_idle_contract_may_take_base_leases(): ...          # reservation given back -> admitted
def test_check_rates_marks_and_clears_short(): ...
def test_contracted_miner_switch_drops_base_leases_free(): ...  # Review Focus 1, with Task 2
```

- [ ] **Step 2: Run** `pytest tests/unit/test_base_priority.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement** the two `Standing` methods (same locked write path as `note_no_show`), the mark in
  `_check_rates`, and the refusal in `BaseOrder.admit`.
- [ ] **Step 4: Run** the new tests plus `pytest tests/unit/test_order_contracts*.py tests/unit/test_miner_standing.py -q`. Expected: PASS.
- [ ] **Step 5: Commit** `feat(base): contracts first, refuse base leases to coldkeys a contract needs`

### Task 4: Audit wiring for base jobs

**Files:**
- Modify: `reliquary/validator/eval_control.py` (where contract orders get `standing`, `coldkey_of`, `order_q` and the auditor `_standing`), `reliquary/validator/corpus_auditor.py` (`_feed_standing` used for base jobs too)
- Test: `tests/unit/test_base_audit.py`

**Interfaces:**
- Consumes: Task 1 `job_auction` → `BaseOrder`.
- Produces: base jobs are built with `order_q = max(Q_MIN, params.audit_q or Q_MIN)`. Their records carry `lease_q`.
  Clean audited tokens of a base job go to `Standing.audited` exactly like a contract job's.

- [ ] **Step 1: Write the failing tests**

```python
def test_base_records_sampled_at_lease_q(): ...             # q=1 new coldkey, q→0.02 trusted
def test_base_audit_feeds_clean_tokens_only():
    # after a clean audited base record: standing q falls; reliability and cap_slots unchanged
def test_base_no_audit_card_charges_nothing(): ...         # Review Focus 4
```

- [ ] **Step 2: Run** `pytest tests/unit/test_base_audit.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement** the wiring. A base job passes `standing`, `coldkey_of` and `order_q` into `job_auction`,
  and the auditor's `_standing` is set for it.
- [ ] **Step 4: Run** the new tests plus `pytest tests/unit/test_corpus_auditor_lease_q.py -q`. Expected: PASS.
- [ ] **Step 5: Commit** `feat(base): audit base records at their coldkey's share`

### Task 5: Per-hotkey output tokens in every period archive

**Files:**
- Modify: `reliquary/validator/corpus_period_settlement.py` (`_archive`, pending state)
- Test: `tests/unit/test_corpus_period_settlement.py`

**Interfaces:**
- Produces: archive key `tokens_by_hotkey: {hotkey: int}`, holding the verified output tokens of records whose
  verdict passed in this archive's batch. Tail twins are excluded, as in `_add`. It is written for every pricing
  mode. A base job's archive has `rewards_by_hotkey` all 0 and `tokens_by_hotkey` filled. Part B's 10 % split
  reads this key.

- [ ] **Step 1: Write the failing tests** `test_archive_lists_tokens_by_hotkey`, `test_base_archive_pays_nothing_counts_tokens`, `test_pending_written_by_older_binary_has_no_key` (an older pending archive is written without the key).
- [ ] **Step 2: Run** them. Expected: FAIL.
- [ ] **Step 3: Implement** the key, accumulated beside `pending["tokens"]`.
- [ ] **Step 4: Run** `pytest tests/unit/test_corpus_period_settlement.py -q`. Expected: PASS.
- [ ] **Step 5: Commit** `feat(settlement): per-hotkey output tokens in period archives`

### Task 6: Prompt stock builder

**Files:**
- Create: `reliquary/base_task/__init__.py`, `reliquary/base_task/sources.py` (the source table), `reliquary/base_task/stock.py` (build), `reliquary/cli/main.py` (`reliquary base-stock build|list`)
- Test: `tests/unit/test_base_stock.py`

**Interfaces:**
- Produces: `SOURCES: tuple[StockSource, ...]`. Each `StockSource` has `name, hf_repo, split, domain, licence,
  verifiable, weight, row_to_prompt(row) -> (prompt: str, reference: dict | None) | None`. The domains and weights
  are those of spec §5. Excluded sources are refused by name.
- `build_stock(out: Path, *, total: int, seed: int, eval_sets: Path, shard_size: int = 200_000) -> list[ShardCard]`.
  Steps:
  1. Stream each source.
  2. Normalise the text and drop exact duplicates by sha256.
  3. Drop near duplicates by MinHash (128 perms, Jaccard ≥ 0.8; `datasketch` in a new `stock` extra).
  4. Drop prompts sharing a 13-gram with any prompt of our eval sets (`eval_sets` directory).
  5. Drop WildChat rows matching the PII and secret patterns (email, phone, API-key regexes).
  6. Sample to the domain weights.
  7. Write shards in eval-set format with `reliquary/eval/sets.py::_write_set` (made public as `write_set`):
     verifiable shards carry `grading.jsonl`, and `set.json` records `n` (4 or 1).
  Writes `manifest.json`, listing each shard's `prompt_source` and counts per domain and source.
- `ShardCard = {set_id, prompt_source, count, n, domains: dict[str, int]}`.

- [ ] **Step 1: Write the failing tests** on tiny fake sources:
  - `test_excluded_licence_refused`;
  - `test_exact_and_near_duplicates_dropped`;
  - `test_eval_13gram_dropped`;
  - `test_pii_rows_dropped`;
  - `test_weights_respected_within_2pct`;
  - `test_shards_are_valid_eval_sets` (`parse_eval_source` + `load_eval_rows` read them back);
  - `test_references_never_in_prompts_jsonl`;
  - `test_manifest_has_no_prompt_twice_across_shards` (Review Focus 3).
- [ ] **Step 2: Run** `pytest tests/unit/test_base_stock.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement** `sources.py`, `stock.py` and the CLI.
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit** `feat(base): prompt stock builder`

### Task 7: Grading and dataset snapshot

**Files:**
- Create: `reliquary/base_task/export.py`, CLI `reliquary base-stock export`
- Test: `tests/unit/test_base_export.py`

**Interfaces:**
- Consumes: shard `grading.jsonl` (Task 6), the corpus records in R2 (`reliquary/corpus/export.py` readers).
- Produces: `export_snapshot(job_ids, out: Path) -> dict`. It writes `all.jsonl` with every record: prompt id,
  sample, seed, output, token counts, `truncated`, and `correct: bool | None`. It also writes `filtered.jsonl`, which
  keeps correct verifiable answers and non-truncated non-verifiable answers, deduplicated by output sha256, and a
  `stats.json`.
- Grading: maths and science through the existing answer grader (`reliquary/eval/grading.py`). Code is marked
  `correct: None` in V1: running tests is left for a later task. Grading never changes pay.

- [ ] **Step 1: Write the failing tests** `test_math_answer_marked`, `test_code_left_ungraded`, `test_truncated_flagged_and_filtered`, `test_filtered_dedup`.
- [ ] **Step 2: Run** them. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** them. Expected: PASS.
- [ ] **Step 5: Commit** `feat(base): grade and export base task records`

### Task 8: Miners rank the base order last; docs

**Files:**
- Modify: `reliquary/miner/order_follow.py`, `reliquary/miner/agentic_follow.py` (`rank`, `choose_order`), `reliquary/miner/corpus_miner.py` (on a won contract: release open base leases through `/corpus/jobs/{job_id}/lease/release`)
- Modify: `docs/mining-orders.md` (base section), `docs/orders.md` (pricing `base`, creating a base order from a manifest shard)
- Test: `tests/unit/test_base_miner.py`

**Interfaces:**
- Consumes: the view's `"pricing": "base"` (Task 1) and the refusal `contracted_elsewhere` (Task 3).
- Produces: followers start a base job only when no customer order is reachable. A held contract or a reachable
  priced order preempts it. On `contracted_elsewhere`, the child stops leasing on the base job until the next follower pass.

- [ ] **Step 1: Write the failing tests** `test_base_ranked_last`, `test_contract_preempts_base_and_releases_leases`, `test_contracted_elsewhere_stops_base_child`, `test_base_exhausted_job_moves_to_next_shard` (Review Focus 3, follower side).
- [ ] **Step 2: Run** them. Expected: FAIL.
- [ ] **Step 3: Implement**, then write both docs sections. They cover: the 10 % share coming in Part B, free drops, `contracted_elsewhere`, and how a base order is created with `reliquary jobs create --pricing base --prompt-source <shard>`.
- [ ] **Step 4: Run** the new tests plus the focused miner suites. Then run the full `pytest tests/unit -q -p no:cacheprovider --deselect tests/unit/test_corpus_seed_metadata.py::test_seeding_from_whole_records_takes_tens_of_minutes` and compare its failure list with base e67b59a0's.
- [ ] **Step 5: Commit** `feat(miner): base order last; docs for the base task`

### Measurements (before any live base order; not code)

- Qwen3.8-27B FP8 forced-draw replay is exact across batch sizes 1/8/64. If it is not, switch to Nanbeige4.3-33B FP8.
- Throughput on one H100 and one H200 at medium effort.
- Current miner emission and alpha price, read on-chain.

---

## Part B — the fixed 10 % share (later, on grizz's J+2 branches)

Start only after `ledger/j2-payout` (#597, containing #595) is the base. #598 is already on main. Rebase Part A onto it first.

### Task 9: Token weight table

> Superseded by ruling R34 (2026-11-30): V1 splits the fixed share by plain token count, so the table, its bench
> and its fallback were built and then removed. A per-model rule comes later.

- Registry key `token_weights: {checkpoint_repo@revision: float}`, versioned and published; reference
  Qwen3.8-27B FP8 = 1.0, values rounded to 0.05.
- `scripts/token_weight_bench.py <checkpoint>`: vLLM, saturating batch, 512-token prompts, 2,048-token outputs;
  prints H100-seconds per output token and the weight against the reference run.
- Fallback for an unmeasured checkpoint: active parameters ÷ 27e9 rounded to 0.05 (read from its config), logged.
- Tests: fallback used and logged for an unmeasured checkpoint, rounding, the table round-trips.

### Task 10: The 10 % term in the weight setter

> Ruling R34 (2026-11-30): the split is by `tokens_by_hotkey` alone (no `token_weight` factor); an archive without
> it counts nothing. The rest of this task stands.

- In `WeightOnlyValidator._period_weights`/`_replay_ema`, each epoch gets a fixed reserve
  `FIXED_SHARE = 0.10`, split by `tokens_by_hotkey × token_weight` over the archives whose hold ended in that
  epoch, on every rail, collector rail included.
- The global clamp applies to the task total only, scaled to fit `1 − FIXED_SHARE`. Each hotkey's cut is written
  to a per-epoch overflow list for the manual payout. An epoch with no tokens burns its 10 %.
- #598's unpaid share becomes `1 − FIXED_SHARE − weight-paid total`.
- #595's reconciliation test (`_period_weights` + `_replay_ema`, pinned to 1e-8 alpha) is updated with the new term.
- Tests:
  - `test_fixed_share_never_clamped`;
  - `test_overflow_list_records_cut`;
  - `test_empty_epoch_burns_fixed_share`;
  - `test_collector_rail_tokens_count`;
  - `test_unpaid_share_with_fixed_share`;
  - the reconciliation pin.

### Task 11: RL tokens (when RL relaunches)

- The RL ledger archives gain `tokens_by_hotkey` (matched tokens), so they join the split.
