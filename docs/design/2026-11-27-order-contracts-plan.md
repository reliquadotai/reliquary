# Order Contracts Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A new pricing mode `contract` for orders and RL tasks: sealed bids in a window before the task, each miner
paid its own offer, committed miners with a waitlist, exits that cost the replacement, per-coldkey reliability and
an audit share `q_i` enforced per lease.

**Architecture:** A core class `OrderContracts` (`reliquary/corpus/order_contracts.py`) with the public interface of
`TokenAuction`, selected per task by registry `pricing: "contract"`. Per-coldkey state shared by orders and RL lives
in `reliquary/corpus/miner_standing.py` (one file-locked JSON per host). Demand comes from an adapter
(`reliquary/corpus/contract_demand.py`): the audit card for orders, the trainer buffer for RL. Callers keep their
`auction is None` / `isinstance(terms, str)` branching; only the window, the exit and the per-lease `q` are new paths.

**Tech Stack:** Python 3.11, FastAPI routers, pydantic request models, pytest, `fcntl` file locks.

**Spec:** `docs/design/2026-11-27-order-contracts-design.md` (read it before any task; section numbers below refer
to it).

## Global Constraints

- Branch `docs/order-contracts` in `~/worktrees/catalyst-contracts`. Commit per task. Never push.
- Repo artifacts (code, comments, docs, commit messages) in English. Short comments.
- Mode `auction` keeps working unchanged; every new behaviour is behind `pricing: "contract"`.
- No rule where one miner's offer changes another miner's pay. A lease always pays its holder's own frozen offer.
- Our outages (validator restart, `validator_fault`, trainer down) never count against a miner: no lapse penalty, no
  reliability loss, no disappearance.
- Prices inside the core are pool share per token (`AuctionParams.share_of`); wire values are alpha per Mtoken
  (`micro_alpha_per_mtoken` / 1e6), as today.
- Defaults (module constants, overridable by registry params where named):
  `CONTRACT_WINDOW_SECONDS=120` (param `contract_window_seconds`), `QUEUE_MAX_CARD_SECONDS=1800`,
  `QUEUE_TARGET_CARD_SECONDS=600`, `PACE_EWMA_SECONDS=1200`, `QUEUE_TAU_SECONDS=900`, `STEP_FRACTION=0.10` per
  `STEP_SECONDS=300`, `DEAD_BAND=0.10`, `R_PRIOR_DELIVERED=8_000_000`, `R_PRIOR_COMMITTED=10_000_000`,
  `STANDING_HALF_LIFE_SECONDS=7*86400`, `Q_MIN=0.02`, `Q_T0=5_000_000` tokens, `Q_LAMBDA=1.0`,
  `NEW_COLDKEY_SLOTS=16`, `CAP_FACTOR=1.5`, `EXIT_NOTICE_SECONDS=600`, `DISAPPEAR_SECONDS=900`,
  `DISAPPEAR_RATE=0.5`, `LEASE_FLOOR_SECONDS=300`, `LEASE_NO_HISTORY_SECONDS=900`, `EXIT_HORIZON_SECONDS=7200`,
  `REPLACEMENT_WINDOW_SECONDS=1800`, `TAIL_SHARE=0.02`, `TOPUP_AFTER_SECONDS=900`, `TOPUP_WINDOW_SECONDS=120`.
- Standing state: `<RELIQUARY_AUCTION_STATE_DIR>/standing.json`, written under `fcntl.flock` on
  `standing.json.lock`; in memory when the env var is unset.

## Review Focus

- A restart during the window: the window reopens for its full length, offers already posted are kept (Task 4 test
  `test_restart_during_window_reopens_full_length`).
- A miner bidding on two tasks of the same market with the same GPUs: the second window only counts the capacity
  left free (Task 2 `test_capacity_reserved_across_contracts`, Task 4 `test_second_window_sees_only_free_capacity`).
- No offer at all in the window and no standing offer: the task does not stall; a top-up window opens after
  `TOPUP_AFTER_SECONDS` (Task 5 `test_empty_window_opens_topup`).
- A coldkey resolution that fails (hotkey not in the metagraph): the hotkey is its own operator `hotkey:<ss58>`,
  as `CorpusAuditor._operator` does, never a crash (Task 2 `test_unknown_coldkey_falls_back_to_hotkey`).
- An eval order (`audit_q == 1`): every lease carries `q = 1`, nothing is sampled (Task 8
  `test_eval_order_audits_everything`).

---

### Task 1: Accept `pricing: "contract"`

**Files:**
- Modify: `reliquary/corpus/token_auction.py:54-59,192-213` (constants, `auction_params`)
- Modify: `reliquary/shared/task_registry.py:166-173,213-235,610-615`
- Modify: `reliquary/cli/main.py:914-917,993-1009,1037-1040`
- Modify: `reliquary/admin/service.py:1420-1428`
- Modify: `reliquary/validator/rl_auction.py:49-50,69-76`
- Test: `tests/unit/test_token_auction.py`, `tests/unit/test_corpus_task_registry.py`, `tests/unit/test_rl_auction.py`

**Interfaces:**
- Produces: `PRICING_CONTRACT = "contract"`, `CONTRACT_PARAMS = ("contract_window_seconds",
  "audit_cost_alpha_per_mtoken")` in `token_auction.py`; `pricing_mode(params: Mapping | None) -> str | None`
  (`"auction"`, `"contract"` or None; raises `ValueError` on anything else); `auction_params(params)` now returns an
  `AuctionParams` for both modes (same ceiling/emission rules). `contract_window_seconds(params) -> int`
  (default 120, within [30, 3600]); `audit_cost_share(params, ap: AuctionParams) -> float` (default 0.0).
- `rl_auction_declared(params)` is True for both modes; `auction_settings` keeps `pricing` in the settings it returns.

- [ ] **Step 1: Write the failing tests**

```python
def test_contract_pricing_is_accepted():
    p = {"pricing": "contract", "max_price_per_token": 1e-6, "max_price_emission": 100.0}
    assert pricing_mode(p) == "contract"
    assert auction_params(p).ceiling == 1e-6
    assert contract_window_seconds(p) == 120

def test_unknown_pricing_refused():
    with pytest.raises(ValueError):
        pricing_mode({"pricing": "dutch"})

def test_registry_accepts_contract_task(...):   # corpus and RL mechanisms, period_ema settlement
def test_set_cap_updates_contract_params(...):  # contract_window_seconds kept/updated like AUCTION_PARAMS
def test_rl_contract_settings(...):             # auction_settings(...) with pricing "contract" -> settings["pricing"] == "contract"
```

- [ ] **Step 2: Run** `pytest tests/unit/test_token_auction.py tests/unit/test_corpus_task_registry.py tests/unit/test_rl_auction.py -q` — the new tests FAIL.
- [ ] **Step 3: Implement.** `auction_params` checks `pricing_mode(params) is not None` instead of the literal.
  Registry: `_validate_pricing` and `_validate_token_price` use `pricing_mode`; `CONTRACT_PARAMS` require a pricing
  and are popped/updated in `set_cap` like `AUCTION_PARAMS`. CLI `--pricing` choices `auction|contract|none`,
  `--contract-window-seconds`. Admin `order_pricing()` accepts `""`, `"auction"`, `"contract"`.
- [ ] **Step 4: Run** the same command — all PASS, and `pytest tests/unit -q -k "auction or registry or admin"` unchanged.
- [ ] **Step 5: Commit** `feat(pricing): accept the contract pricing mode`

---

### Task 2: Miner standing (reliability, capacity, standing offers, `q_i`)

**Files:**
- Create: `reliquary/corpus/miner_standing.py`
- Test: `tests/unit/test_miner_standing.py`

**Interfaces:**
- Produces:
  - `operator_id(hotkey: str, coldkey_of: Callable[[str], str | None] | None) -> str` — `"coldkey:<ss58>"` or
    `"hotkey:<ss58>"`, same strings as `CorpusAuditor._operator`.
  - `class Standing(path: Path | None, *, clock: Callable[[], float] = time.time)`:
    - `reliability(op: str) -> float` — `(delivered + 8e6) / (committed + 1e7)`, counters halved every 7 days
      (continuous decay `0.5 ** (dt / half_life)` applied on read and write).
    - `committed(op: str, tokens: float)`, `delivered(op: str, tokens: float)`.
    - `audited(op: str, tokens: float, clean: bool)` — clean adds to `clean_audited_tokens`; a failure sets it to 0.
    - `q(op: str, order_q: float, *, record_value: float | None = None, held: float | None = None) -> float` —
      spec section 10; `order_q >= 1` returns 1; `held is None` replaces the third term with `order_q`;
      result clamped to `[Q_MIN, 1]`.
    - `cap_slots(op: str, market: str) -> int` — `max(NEW_COLDKEY_SLOTS, ceil(CAP_FACTOR * peak))`, `peak` = the
      most slots the operator kept delivering at once over the last 7 days (`note_busy(op, market, slots)`).
    - `note_busy(op: str, market: str, slots: int)`.
    - `reserve(op: str, market: str, contract_id: str, slots: int)`, `release(contract_id: str)`,
      `free_slots(op: str, market: str, declared: int) -> int` — `declared - sum(other reservations)`, never < 0.
    - `post_standing(hotkey: str, op: str, market: str, price: float, capacity: int)` (capacity 0 withdraws),
      `standing_offers(market: str) -> dict[str, tuple[float, int]]` (hotkey -> (price, capacity)).
  - `shared_standing(clock=time.time) -> Standing` — process singleton on `<RELIQUARY_AUCTION_STATE_DIR>/standing.json`.
- Every mutating call reloads under `fcntl.flock`, applies, writes `.tmp` + `os.replace`. Reads use the cached copy
  reloaded when the file's mtime changed.

- [ ] **Step 1: Write the failing tests**

```python
def test_prior_reliability_is_0_8(standing):
    assert standing.reliability("coldkey:A") == pytest.approx(0.8)

def test_counters_halve_in_a_week(standing, clock):
    standing.committed("coldkey:A", 10e6); standing.delivered("coldkey:A", 0)
    clock.now += 7 * 86400
    assert standing.reliability("coldkey:A") == pytest.approx(8e6 / 15e6)

def test_q_new_coldkey_is_one_and_falls_with_clean_audits(standing):
    assert standing.q("coldkey:A", 0.1, held=1e9) == 1.0
    standing.audited("coldkey:A", 50e6, clean=True)
    assert standing.q("coldkey:A", 0.1, record_value=1.0, held=1e9) == pytest.approx(Q_MIN, abs=1e-3)

def test_q_without_ledger_never_below_order_q(standing):
    standing.audited("coldkey:A", 50e6, clean=True)
    assert standing.q("coldkey:A", 0.1) == 0.1

def test_failed_audit_resets_trust(standing): ...
def test_eval_order_q_is_one(standing): assert standing.q("coldkey:A", 1.0, held=1e9) == 1.0
def test_cap_slots_new_and_peak(standing): ...      # 16 for a new op; 1.5 x peak after note_busy(…, 40) -> 60
def test_capacity_reserved_across_contracts(standing):
    standing.reserve("coldkey:A", "m", "c1", 6)
    assert standing.free_slots("coldkey:A", "m", 10) == 4
    standing.release("c1")
    assert standing.free_slots("coldkey:A", "m", 10) == 10
def test_two_processes_share_the_file(tmp_path, clock): ...   # two Standing objects on one path see each other's writes
def test_unknown_coldkey_falls_back_to_hotkey():
    assert operator_id("5H", lambda h: None) == "hotkey:5H"
```

- [ ] **Step 2: Run** `pytest tests/unit/test_miner_standing.py -q` — FAIL (module missing).
- [ ] **Step 3: Implement** `miner_standing.py` as specified.
- [ ] **Step 4: Run** the same command — PASS.
- [ ] **Step 5: Commit** `feat(contracts): per-coldkey standing shared by orders and RL`

---

### Task 3: Demand adapters

**Files:**
- Create: `reliquary/corpus/contract_demand.py`
- Test: `tests/unit/test_contract_demand.py`

**Interfaces:**
- Produces:
  - `class Demand(Protocol)`: `needed_slots(now: float) -> int | None` (None: no signal yet),
    `waiting_seconds(now: float) -> float` (how long demand has gone unmet by its source's own measure).
  - `class Limiter(*, fraction=0.10, step_seconds=300, dead_band=0.10)`: `apply(now: float, raw: int) -> int` —
    first call returns `raw`; later, a raw value within ±10 % of the current one keeps the current one; otherwise
    the current one moves toward raw by at most `max(1, fraction * current)` per `step_seconds`.
  - `class OrderDemand(*, audit: Callable[[], tuple[float, float | None] | None], backlog_tokens: Callable[[], float | None], q_avg: Callable[[], float], slot_rate: Callable[[], float | None], market_share: Callable[[], float | None] | None = None, clock)`
    — spec section 7: `A_avg` = EWMA (`PACE_EWMA_SECONDS`) of `audit()[0]` (already "per busy second × live
    executors", `eval_control.py:1128`); `rate = A_avg / q_avg + (queue_target - queue_now) / QUEUE_TAU_SECONDS`
    where queue values are in tokens (`queue_target = QUEUE_TARGET_CARD_SECONDS * A_avg`); the queue never exceeds
    `QUEUE_MAX_CARD_SECONDS * A_avg` (above it the second term is the full drain); when `market_share` returns a
    value (the `MarketPace.target(job)`), `rate = min(rate, market_share())`; `needed_slots = ceil(rate /
    slot_rate())`, then `Limiter`. `waiting_seconds` = time since needed slots first exceeded what the caller last
    reported as committed (`note_committed(slots: int)`).
  - `class RlDemand(*, budget: Callable[[], int], trainer_waiting: Callable[[], float])` — `needed_slots` =
    `budget()` through a `Limiter`; `waiting_seconds` = `trainer_waiting()`.
  - `rl_trainer_waiting(db_path, clock) -> Callable[[], float]` — seconds since the start of the open row
    (`end IS NULL`) of `rl_trainer_waits` (`rl_buffer.py:32`), 0 when none. Never calls `drain_tick` (the price loop
    owns it).

- [ ] **Step 1: Write the failing tests**

```python
def test_limiter_dead_band_and_step(clock):
    lim = Limiter(); assert lim.apply(clock(), 100) == 100
    assert lim.apply(clock(), 108) == 100            # inside ±10 %
    assert lim.apply(clock(), 200) == 110            # at most +10 % per step
    assert lim.apply(clock(), 200) == 110            # same step
    clock.now += 300; assert lim.apply(clock(), 200) == 121

def test_short_audit_stall_does_not_move_slots(clock): ...   # one minute of A=0 inside the EWMA keeps needed slots
def test_full_queue_drains(clock): ...                       # queue at QUEUE_MAX -> rate < A_avg / q_avg
def test_market_share_caps_rate(clock): ...
def test_rl_demand_follows_budget_and_trainer_wait(tmp_path, clock): ...  # rl_trainer_waits open row 400 s ago -> 400
```

- [ ] **Step 2: Run** `pytest tests/unit/test_contract_demand.py -q` — FAIL.
- [ ] **Step 3: Implement** `contract_demand.py`.
- [ ] **Step 4: Run** — PASS.
- [ ] **Step 5: Commit** `feat(contracts): demand from the audit card and the trainer`

---

### Task 4: `OrderContracts` core: window, selection, leases, view, persistence

**Files:**
- Create: `reliquary/corpus/order_contracts.py`
- Create: `tests/unit/contract_helpers.py` (`Clock`, `FakeDemand(slots, waiting=0)`, `make_contracts(**kw)`
  returning `(contracts, clock, standing, book)`; `book` is a holdings counter like `Book` in `test_token_auction.py`)
- Test: `tests/unit/test_order_contracts.py`
- Modify: `reliquary/corpus/token_auction.py:217-225` (`Terms` gains `q: float | None = None`)

**Interfaces:**
- Consumes: `Standing`, `operator_id` (Task 2); `Demand` (Task 3); `AuctionParams`, `Terms`, `NO_ASK`,
  `ALLOWANCE_FULL`, `ASK_ABOVE_PRICE` (`token_auction.py`).
- Produces:
  - Refusals `WINDOW_OPEN = "bidding"`, `NOT_CONTRACTED = "not_contracted"`, `WINDOW_CLOSED = "window_closed"`,
    `EXITING = "exiting"`.
  - `@dataclass Contract(contract_id, hotkey, operator, price, slots, started_at, state, allowance=0,
    exit_at=None, delivered_tokens=0.0, delivered_value=0.0, replaces=None)`; states `active`, `releasing`,
    `exiting`, `ended`.
  - `class OrderContracts(params: AuctionParams, *, kind: Literal["order", "rl"], job_id: str, market: str,
    demand: Demand, standing: Standing, coldkey_of: Callable[[str], str | None] | None = None,
    order_q: float = 1.0, audit_cost: float = 0.0, window_seconds: int = 120, remaining_tokens:
    Callable[[], float | None] | None = None, held_of: Callable[[str], float | None] | None = None,
    holdings: Callable[[], Mapping[str, int]] | None = None, outage: Callable[[], bool] | None = None,
    clock=time.time, mean_tokens: float = 1000.0, state_path=None)`.
  - Same methods and signatures as `TokenAuction`: `bind_holdings`, `merit` (False), `measures` (False),
    `bind_merit(**kw)` (no-op), `note_progress(filled, total)`, `post_ask(hotkey, alpha_per_mtoken, capacity=None,
    swap=False) -> str | None`, `swaps(hotkey)` (False), `ask_of(hotkey)`, `note_request(hotkey)`, `admit(hotkey)
    -> Terms | str`, `set_aside(hotkey, until)`, `unreserve(terms)`, `lease_seconds(hotkey, default, held=0)`,
    `observe_delivery(hotkey, seconds, offer=None, tokens=None)`, `lease_ended(hotkey, price, held_fraction)`,
    `take_debit(hotkey, value)`, `refund_debit(hotkey, amount)`, `observe_tokens(n)`, `debt_alpha(hotkey)`,
    `view(hotkey=None) -> dict`, `snapshot() -> dict`, `restore(state)`, `save(*, force=False)`, `state_path`,
    `params` (the `AuctionParams`).
  - New: `phase -> Literal["bidding", "running", "topup", "ended"]`, `tick()` (runs closing, pacing, exits; called
    at the top of `admit`, `post_ask` and `view`, at most every 30 s for pacing), `exit(hotkey) -> str | None`,
    `end()` (task over: every contract `ended`, reservations released, no exit debt).
- Behaviour for this task (pacing, exits and top-up come in Tasks 5-6):
  - Window opens at construction. `post_ask` in `bidding` stores a sealed bid `(price, capacity)` (replacing the
    hotkey's earlier one); above the ceiling → `ASK_ABOVE_PRICE`; outside `bidding`/`topup` → `WINDOW_CLOSED`.
  - Close (first `tick` after `opened_at + window_seconds`): candidates = bids, plus standing offers of the market
    (`Standing.standing_offers(market)`) for hotkeys that posted nothing. Each candidate's usable capacity =
    `min(capacity, standing.cap_slots(op, market), standing.free_slots(op, market, capacity))`.
    Rank by `adjusted = price * (1 + (1 - r)) + q * audit_cost` with `r = standing.reliability(op)`,
    `q = standing.q(op, order_q, held=held_of(...) if held_of else None)` for `kind == "order"`, `q = 0` for RL.
    Walk the ranking until `demand.needed_slots(now)` (fallback `params.initial_leases`) is covered; the last one may
    be partial. Contracts are written and reserved in the standing; the rest is the waitlist (ranked list of
    `(hotkey, op, price, capacity)`).
  - `admit`: `bidding` → `WINDOW_OPEN`; no live contract → `NOT_CONTRACTED`; `exiting` → `EXITING`; held + reserved
    ≥ allowance → `ALLOWANCE_FULL`; else `Terms(price=c.price, hotkey, offer=c.price, q=lease_q)` where
    `lease_q = standing.q(...)` for orders and None for RL. In this task `allowance = slots`.
  - `lease_seconds`: `min(default, max(LEASE_FLOOR_SECONDS, 2 * median delivery))`, `LEASE_NO_HISTORY_SECONDS` with
    fewer than 8 deliveries.
  - `observe_delivery`: adds tokens to the contract's `delivered_tokens`/`delivered_value` and to
    `standing.delivered`; feeds `standing.note_busy` with the hotkey's held count.
  - `take_debit`/`refund_debit`/`debt_alpha`: same rules as `TokenAuction`.
  - `view(hotkey)`: `pricing: "contract"`, `phase`, `window_ends_at`, `ceiling_alpha_per_mtoken`, `contracts`
    (count), `waitlist` (count), `budget` (needed slots), `leased`; with `hotkey`: `contract` (`price_alpha_per_mtoken`,
    `slots`, `allowance`, `state`) or None, `waitlisted: bool`, `allowance`, `held`, `debt_alpha`, `q`,
    `reliability`, and `price_alpha_per_mtoken` = its contract price (None if none). Never another miner's offer.
    After `end()`: `accepted_offers` `{min, median, max, count}` and `exits`.
  - `snapshot`/`restore`: bids, contracts, waitlist, debts, deliveries, phase. A snapshot taken in `bidding`
    restores with `opened_at = now` (full window again).

- [ ] **Step 1: Write the failing tests**

```python
def test_leases_refused_during_window(): assert c.admit("A") == WINDOW_OPEN
def test_sealed_bid_replaced_and_hidden(): ...        # second post replaces; view("B") never shows A's price
def test_bid_above_ceiling_refused(): ...
def test_selection_cheapest_adjusted_first_last_partial():
    # demand 10 slots; bids A 0.2/6, B 0.1/6, C 0.3/6 -> B 6, A 4 (partial), C waitlist
def test_unreliable_miner_ranks_behind(): ...         # same offer, r 0.4 vs 0.9 -> the 0.9 one first
def test_standing_offer_counts_when_no_bid(): ...
def test_second_window_sees_only_free_capacity(): ... # two OrderContracts on one market, one coldkey
def test_pays_own_offer(): t = c.admit("A"); assert t.price == pytest.approx(share_of(0.2)) and t.offer == t.price
def test_lease_carries_q_for_orders_not_rl(): ...
def test_lease_seconds_short(): ...                   # no history -> 900; median 100 s -> 300; median 400 -> 800
def test_restart_during_window_reopens_full_length(tmp_path): ...
def test_restart_keeps_contracts_and_debts(tmp_path): ...
def test_view_after_end_publishes_distribution_only(): ...
```

- [ ] **Step 2: Run** `pytest tests/unit/test_order_contracts.py -q` — FAIL.
- [ ] **Step 3: Implement** the class (one `threading.RLock`; read `holdings` before taking it, as `TokenAuction.admit` does).
- [ ] **Step 4: Run** — PASS; `pytest tests/unit/test_token_auction.py -q` still PASS (`Terms.q` defaults to None).
- [ ] **Step 5: Commit** `feat(contracts): sealed window, selection and pay-as-bid leases`

---

### Task 5: Pacing, release, waitlist take-up and top-up

**Files:**
- Modify: `reliquary/corpus/order_contracts.py`
- Test: `tests/unit/test_order_contracts_pacing.py`

**Interfaces:**
- Consumes: Task 4 class; `Demand.needed_slots`, `Demand.waiting_seconds`, `OrderDemand.note_committed`.
- Produces: allowances set by `tick()`; `phase == "topup"` during a top-up window.
- Rules (spec sections 7, 8):
  - `target = demand.needed_slots(now)` (None keeps the last allowances).
  - Orders: walk active contracts in adjusted order, each allowance `min(slots, what is left of target)`; a
    contract left with allowance 0 turns `releasing` (held leases finish, no penalty, reservation released, no
    reliability counted after). Above the committed total, take the waitlist in order at each one's own price
    (new contracts, capacity rules of Task 4).
  - RL: every active contract keeps its place; `allowance = round(slots * min(1, target / committed_total))`,
    at least 1 while target > 0. Above the committed total, the waitlist only when `demand.waiting_seconds(now) >=
    TOPUP_AFTER_SECONDS`.
  - Top-up (both): when target > committed total, the waitlist is empty and the shortfall has lasted
    `TOPUP_AFTER_SECONDS`, open a window of `TOPUP_WINDOW_SECONDS` for the missing slots only; existing contracts
    are untouched; at its close select among its bids as in Task 4 up to the shortfall.
  - Committed volume for reliability: each `tick` adds `contract rate x dt` to `standing.committed` for active
    contracts, skipped while `outage()` is true. Contract rate = allowance × slot rate (`SpeedBook`-style tokens per
    lease-second measured on the contract's deliveries, market median before 8 deliveries).

- [ ] **Step 1: Write the failing tests**

```python
def test_slow_card_minute_keeps_leases(): ...         # FakeDemand dips one tick inside dead band -> allowances unchanged
def test_demand_down_releases_dearest_first(): ...    # orders: dearest becomes releasing, no debt, no reliability loss
def test_demand_up_takes_waitlist_at_own_price(): ...
def test_rl_scales_everyone_keeps_place(): ...        # target halves -> each allowance halves, no state change
def test_rl_waitlist_only_after_trainer_waits(): ...
def test_empty_window_opens_topup(): ...              # no bids, no standing -> after 900 s phase == "topup"
def test_topup_never_replaces_contracted_miner(): ...
def test_outage_counts_no_commitment(): ...
```

- [ ] **Step 2: Run** `pytest tests/unit/test_order_contracts_pacing.py -q` — FAIL.
- [ ] **Step 3: Implement** in `tick()`.
- [ ] **Step 4: Run** — PASS, plus Task 4's tests.
- [ ] **Step 5: Commit** `feat(contracts): pace leases on demand, waitlist and top-up`

---

### Task 6: Exits, disappearance, debts, restart grace

**Files:**
- Modify: `reliquary/corpus/order_contracts.py`
- Test: `tests/unit/test_order_contracts_exits.py`

**Interfaces:**
- Consumes: Tasks 4-5.
- Produces: `exit(hotkey) -> None | str` (None accepted; `NOT_CONTRACTED`); `@dataclass ExitClaim(claim_id,
  hotkey, operator, own_price, slots, volume_left, at, announced: bool, fills: list[tuple[int, float]])`.
- Rules (spec section 11):
  - Announced: state `exiting`, `exit_at = now + EXIT_NOTICE_SECONDS`; no new leases; at `exit_at` the contract
    ends, its reservation is released and its slots are refilled.
  - Disappearance: two or more lapses (`lease_ended` with fraction 1) within `DISAPPEAR_SECONDS`, or measured rate
    < `DISAPPEAR_RATE` × contract rate for `DISAPPEAR_SECONDS`, both outside `outage()`. Held leases are left to
    expire; the contract ends at once. *(Plan call: "its leases lapse" read as two lapses, so one slow record is
    not a disappearance.)*
  - Every lapse is charged as today (`price × mean_tokens`), which is `LAPSE_PENALTY`; lapses during `outage()` or
    within `default lease seconds` after `restore` are not charged.
  - Refill order: waitlist (own price) → other contracted miners up to their capacity (their price) → orders only: a
    top-up window for the rest (Task 5 machinery). Each fill is appended to the claim's `fills` when it happens
    within `REPLACEMENT_WINDOW_SECONDS`.
  - `volume_left` = contract rate × remaining time; orders: remaining time = `remaining_tokens()` / total contracted
    rate; RL: `EXIT_HORIZON_SECONDS`.
  - Claim resolution at `at + REPLACEMENT_WINDOW_SECONDS`: unfilled slots cost the ceiling up to the shortfall still
    open then (nobody available), 0 for the rest (demand fell); `replacement_price` = slot-weighted price;
    `debt = max(0, replacement_price - own_price) × volume_left`, capped by `held_of(hotkey)` when it returns a
    value, else by the contract's `delivered_value`; added to the hotkey's debt (taken by `take_debit`).
  - Reliability: a disappearance adds `volume_left` to `standing.committed`; an announced exit adds only the
    committed volume of the notice it did not honour (leases not delivered during the notice).
  - `end()` resolves nothing: a task that ends removes open claims without debt.

- [ ] **Step 1: Write the failing tests**

```python
def test_announced_exit_finishes_held_leases_then_refills_from_waitlist(): ...
def test_exit_debt_is_price_gap_times_volume_left(): ...   # own 0.1, replacement 0.3, volume_left V -> 0.2*V (shares)
def test_replacement_cheaper_costs_nothing(): ...
def test_unfilled_because_demand_fell_costs_zero(): ...
def test_unfilled_nobody_available_costs_ceiling(): ...
def test_debt_capped_by_held(): ...
def test_disappearance_by_lapses_costs_more_than_announced_exit(): ...  # same miner, two scenarios
def test_no_disappearance_during_outage(): ...
def test_lapses_after_restart_not_charged(tmp_path): ...
def test_task_end_cancels_open_claims(): ...
```

- [ ] **Step 2: Run** `pytest tests/unit/test_order_contracts_exits.py -q` — FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** — PASS, plus Tasks 4-5 tests.
- [ ] **Step 5: Commit** `feat(contracts): exits, replacement debts and disappearance`

---

### Task 7: Orders wiring and routes

**Files:**
- Modify: `reliquary/corpus/token_auction.py:938-951` (`job_auction` dispatches on `pricing_mode`)
- Modify: `reliquary/validator/eval_control.py:2702-2716` (`_auction_of`), `reliquary/validator/corpus_validator.py:857-863`
- Modify: `reliquary/corpus/draw_leases.py:83,359` (`Lease.q: float | None = None`; `grant(..., q=None)`)
- Modify: `reliquary/validator/corpus_service.py:119,125,1879,2865-2899,2919-2992,3012,3203-3226,3272-3380`
- Modify: `reliquary/infrastructure/corpus_record_store.py:46,124-134,268-282`
- Modify: `reliquary/protocol/corpus_submission.py:327-350`, `reliquary/protocol/signatures.py:826-844`
- Test: `tests/unit/test_order_contracts_routes.py`, `tests/unit/test_corpus_order_list.py`

**Interfaces:**
- Consumes: `OrderContracts` (Tasks 4-6), `OrderDemand` (Task 3), `shared_standing` (Task 2), `pricing_mode` (Task 1).
- Produces:
  - `job_auction(params, *, backlog=None, clock=time.time, mean_tokens=1000.0, state_path=None, job=None,
    demand=None, coldkey_of=None, order_q=1.0, remaining_tokens=None, outage=None) -> TokenAuction | OrderContracts | None`.
  - Record key `lease_q` (optional, not part of the all-or-none `lease_price`/`lease_debit` pair).
  - Routes: `POST /corpus/asks` (`CorpusStandingAskRequest(miner_hotkey, market, micro_alpha_per_mtoken: int ≥ 1,
    capacity: int 0..10000, issued_at, nonce, signature)`, domain `reliquary/corpus-standing-ask/v1`);
    `POST /corpus/jobs/{job_id}/exit` (`CorpusExitRequest(job_id, miner_hotkey, issued_at, nonce, signature)`,
    domain `reliquary/contract-exit/v1`, 404 `not_contracted_pricing` on non-contract jobs).
- Wiring: `_auction_of` builds, for a contract job, `OrderDemand(audit=lambda: dispatcher.audit_pace(model),
  backlog_tokens=…, q_avg=…, slot_rate=…, market_share=lambda: la.market_pace(market, clock).target(job_id))`,
  `coldkey_of=registered.coldkey`, `order_q=entry.params.get("audit_q", 1.0)`, `remaining_tokens` from the job's
  progress, `outage` from the dispatcher's validator-fault state, `standing=shared_standing()`. It reports to
  `MarketPace` like `TokenAuction._report` so `auction` orders on the same card keep their share.
- `_grant_leases` passes `q=terms.q` to `leases.grant`; `_accepted_record` writes `lease_q` from the held lease.
- `/corpus/jobs` (3217-3226): label `entry["pricing"] = view.get("pricing", "auction")`.
- `lease_corpus` refusal detail = `auction.view(hotkey)` for every refusal string, including the new ones.

- [ ] **Step 1: Write the failing tests**

```python
def test_contract_job_builds_order_contracts(...)
def test_lease_refused_bidding_then_granted_at_own_price(fake_r2, ...)
def test_accepted_record_carries_lease_q(...)
def test_standing_ask_route_signed_and_withdrawn_with_zero(...)
def test_exit_route(...)
def test_jobs_list_labels_contract(...)
def test_auction_job_unchanged(...)   # an auction job still gets TokenAuction and the old view
```

- [ ] **Step 2: Run** `pytest tests/unit/test_order_contracts_routes.py tests/unit/test_corpus_order_list.py -q` — FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** — PASS; then `pytest tests/unit -q -k "auction or corpus or lease or order"` — no regression.
- [ ] **Step 5: Commit** `feat(contracts): wire contract orders, standing asks and exits`

---

### Task 8: Per-lease audit share in the auditor

**Files:**
- Modify: `reliquary/validator/corpus_auditor.py:344,598-603,629-635,660,693,942,1105,1604-1629,1822-1833,2201,2238-2300,2603,2799`
- Modify: `reliquary/validator/eval_control.py:1645-1679` (`settle_hold`, `settle_capped`)
- Modify: `reliquary/corpus/audit_policy.py:138-150` (`decision` unchanged in signature; callers pass `replace(params, q=q_i)`)
- Test: `tests/unit/test_corpus_auditor_lease_q.py`

**Interfaces:**
- Consumes: record key `lease_q` (Task 7) via `_lease_terms[sid]`; `Standing.audited` (Task 2).
- Produces: `CorpusAuditor._q_of(sid: str) -> float` (the record's `lease_q`, else `params.q`);
  `CorpusAuditor._sampled() -> bool` (True when `params.q < 1` or any known record has `lease_q < 1`);
  `CorpusAuditor(..., standing: Standing | None = None)`.
- Rules:
  - Per-record reads use `_q_of(sid)`: `_undrawn_by_cached_draw`, `audits_pending`, `_ahead_candidates`, `_decide`
    (the published `draw` record states `"q": q_i`), `_audit_reason`, the `1/q` stake comparison.
  - `_enough` becomes `_enough_for(q)` cached per distinct q.
  - Job-wide gates (`audit_backlog` `sampled`, prefetch loops, `_learn_shortest`, forfeit on confirmed failure,
    `settle_hold`, `settle_capped`) use `_sampled()` instead of `q < 1`.
  - `audit_share()` stays the job's measured share (it now reflects the mix of `q_i`).
  - After a verdict: `standing.audited(self._operator(hotkey), tokens, clean=passed)`; a confirmed failure keeps its
    current forfeit path (all unaudited records of the operator in the hold).
  - In split mode (`order_judge_process.py`) the judge builds its auditor with `standing=shared_standing()`.

- [ ] **Step 1: Write the failing tests**

```python
def test_record_drawn_at_its_own_q(...)            # two records same round: lease_q 1.0 audited, lease_q 0.02 per drawn()
def test_published_draw_states_lease_q(...)
def test_record_without_lease_q_uses_job_q(...)
def test_eval_order_audits_everything(...)          # job q 1 -> every record audited, lease_q ignored
def test_hold_back_uses_lease_q(...)                # recent < 1/q_i
def test_clean_verdict_feeds_standing(...)
```

- [ ] **Step 2: Run** `pytest tests/unit/test_corpus_auditor_lease_q.py -q` — FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** — PASS; then `pytest tests/unit -q -k "audit or stake or judge or draw"` — no regression.
- [ ] **Step 5: Commit** `feat(audit): sample each record at its lease's audit share`

---

### Task 9: Tail duplication

**Files:**
- Modify: `reliquary/corpus/draw_leases.py`, `reliquary/validator/corpus_service.py` (submit path 2127-2302),
  `reliquary/corpus/order_contracts.py`
- Test: `tests/unit/test_order_contracts_tail.py`

**Interfaces:**
- Consumes: `OrderContracts.note_progress(filled, total)`; contracts' measured rates and reliability.
- Produces: `OrderContracts.tail_pair() -> tuple[str, str] | None` (the two fastest contracted hotkeys with
  `reliability >= 0.8`, None when fewer than two); `DrawLeases.grant_twin(hotkey, prompt_index, slot, *, price,
  seconds, offer, q) -> Lease`; record key `tail_twin: true` on the second answer.
- Rules (spec section 12): when a lease lapses and `filled / total >= 1 - TAIL_SHARE`, its slot is granted to both
  hotkeys of `tail_pair()`. The first valid answer fills the slot and is delivered. The second, if valid and before
  its lease expires, is accepted for pay at its holder's price with `tail_twin: true`; delivery and the customer's
  bill skip `tail_twin` records.

- [ ] **Step 1: Write the failing tests**

```python
def test_lapse_in_tail_grants_two_twins(...)
def test_first_valid_answer_delivered_second_paid_not_delivered(...)
def test_lapse_before_tail_not_duplicated(...)
def test_customer_billed_once(...)   # corpus_job_status / delivery count excludes tail_twin
```

- [ ] **Step 2: Run** `pytest tests/unit/test_order_contracts_tail.py -q` — FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** — PASS, plus `tests/unit/test_draw_leases.py`.
- [ ] **Step 5: Commit** `feat(contracts): duplicate the last lapsed prompts of an order`

---

### Task 10: RL wiring

**Files:**
- Modify: `reliquary/validator/rl_auction.py` (`RlAuctions.__init__`, `from_params`, `view`, `allowance`; new `exit`, `end`)
- Modify: `reliquary/validator/rl_async_service.py:376-383,913-916,1185-1220`
- Modify: `reliquary/validator/rl_lease_routes.py:88,512-560` and `reliquary/protocol/signatures.py:1110-1125`
- Modify: `reliquary/validator/rl_ledger.py:565` (board label from the view)
- Test: `tests/unit/test_rl_contracts.py`, `tests/unit/test_rl_contract_routes.py`

**Interfaces:**
- Consumes: `OrderContracts(kind="rl")`, `RlDemand`, `rl_trainer_waiting` (Task 3), `shared_standing`,
  `RegisteredHotkeys.coldkey` (`corpus_registration.py:90`).
- Produces:
  - `RlAuctions.__init__(..., pricing: str = "auction", coldkey_of=None, trainer_waiting=None, standing=None)`:
    with `pricing == "contract"` each env gets `OrderContracts(params, kind="rl", job_id=f"rl-{task_id}-{env}",
    market=f"rl|{env}", demand=RlDemand(budget=lambda env=env: self.budget(env), trainer_waiting=trainer_waiting),
    holdings=…, outage=<trainer dead or validator fault>, …)`. Market without the task id so standing offers span tasks.
  - `RlAuctions.exit(env, hotkey) -> str | None`; `retire()` and `stopped()` call `end()` on every contract env.
  - `AUCTION_REFUSALS` maps `bidding`, `not_contracted`, `exiting`, `window_closed` to themselves.
  - Routes: `POST /rl/asks` (`RlStandingAskBody(miner_hotkey, at, environment, micro_alpha_per_mtoken, capacity
    0..10000, signature)`, domain `reliquary/rl-standing-ask/v1`, stored as market `rl|<environment>`);
    `POST /rl/exit` (`RlExitBody(miner_hotkey, at, environment, signature)`, domain `reliquary/contract-exit/v1`).
  - Commitment counts submitted groups (`LeaseBook.submit` → `delivered`), never trained ones.
  - `build_rl_async` passes `coldkey_of=registered.coldkey` and `trainer_waiting=rl_trainer_waiting(path, clock)`.

- [ ] **Step 1: Write the failing tests**

```python
def test_rl_contract_window_then_same_miners(...)       # after close, a new bidder gets not_contracted
def test_rl_exit_replaced_from_waitlist(...)
def test_rl_debt_capped_by_unsettled_accruals(...)     # held_of reads the hotkey's ACCRUED rl_accruals on the task
def test_rl_pays_contract_price(paid_book)              # rl_ledger._price reads the lease row: own offer
def test_training_end_ends_contracts_without_debt(...)
def test_rl_standing_ask_and_exit_routes(...)
def test_rl_auction_task_unchanged(...)
```

- [ ] **Step 2: Run** `pytest tests/unit/test_rl_contracts.py tests/unit/test_rl_contract_routes.py -q` — FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** — PASS; then `pytest tests/unit -q -k rl` — no regression.
- [ ] **Step 5: Commit** `feat(rl): contract pricing for RL tasks`

---

### Task 11: `debts_by_coldkey` in the archives

**Files:**
- Modify: `reliquary/validator/corpus_period_settlement.py:89,285-331,460-520`
- Modify: `reliquary/validator/rl_ledger.py:231` (period settlement)
- Test: `tests/unit/test_corpus_period_settlement.py`, `tests/unit/test_rl_ledger.py`

**Interfaces:**
- Consumes: verdicts' `lease_debit` (orders), `rl_accruals` debits (RL); `operator_id`.
- Produces: `CorpusPeriodSettler(..., operator_of: Callable[[str], str | None] | None = None)`; archive key
  `debts_by_coldkey: {operator: {"alpha": float, "task_id": str, "hotkeys": [str]}}`, present only when non-empty.
  RL ledger writes the same section in its settled period.

- [ ] **Step 1: Write the failing tests** `test_archive_lists_debts_by_coldkey`, `test_archive_without_debts_has_no_section`, `test_rl_period_debts_by_coldkey`.
- [ ] **Step 2: Run** `pytest tests/unit/test_corpus_period_settlement.py tests/unit/test_rl_ledger.py -q` — FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** — PASS.
- [ ] **Step 5: Commit** `feat(settlement): debts by coldkey in the period archive`

---

### Task 12: Shadow selection on `auction` orders

**Files:**
- Modify: `reliquary/corpus/order_contracts.py` (pure function), `reliquary/validator/eval_control.py:2702-2716`
- Test: `tests/unit/test_order_contracts_shadow.py`

**Interfaces:**
- Produces: `select(candidates: list[Candidate], needed: int, standing: Standing, *, market: str, order_q: float,
  audit_cost: float, kind: str) -> tuple[list[Contract], list[Candidate]]` — the selection of Task 4 extracted as a
  pure function (Task 4's close calls it). `RELIQUARY_CONTRACT_SHADOW=1`: when an `auction` order is wired, after
  `CONTRACT_WINDOW_SECONDS` the auction's live offers are run through `select` and one INFO line is logged
  (`contract shadow job=… contracted=… waitlist=… median_price=…`). Nothing else changes.

- [ ] **Step 1: Write the failing test** `test_shadow_logs_selection_and_changes_nothing` (caplog; the auction's admit results identical with and without the env var).
- [ ] **Step 2: Run** `pytest tests/unit/test_order_contracts_shadow.py -q` — FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** — PASS, plus `tests/unit/test_order_contracts.py`.
- [ ] **Step 5: Commit** `feat(contracts): shadow selection on auction orders`

---

### Task 13: Miners bid in the window, and docs

**Files:**
- Modify: `reliquary/miner/corpus_miner.py:278,596`, `reliquary/miner/agentic_miner.py:302`, `reliquary/miner/agentic_follow.py:55-72`
- Modify: `reliquary/miner/rl_async.py:649-760`, `reliquary/miner/rl_task_choice.py:52`
- Modify: `docs/mining-orders.md`
- Test: `tests/unit/test_corpus_miner_contracts.py`, `tests/unit/test_rl_task_choice.py`, `tests/unit/test_rl_async_miner.py`

**Interfaces:**
- Consumes: views and routes of Tasks 7 and 10.
- Produces:
  - Corpus/agentic miner: on start and every 600 s posts its standing offer per market to `POST /corpus/asks`
    (404 → the validator has no contracts; stop posting). When a job's view shows `phase == "bidding"` it posts
    its per-task ask once; on `bidding` refusals it waits until `window_ends_at`; on `not_contracted` it skips the
    job until `phase` is `topup` or a new job opens; `window_closed` is not an error. `--exit-job <job_id>` CLI calls
    the exit route.
  - RL miner: same with `/rl/asks` and `/rl/exit`; `post_asks` never reposts a per-task bid outside `bidding`/`topup`.
  - `expected_pay`: for a contract env uses the hotkey's own `contract.price_alpha_per_mtoken` when contracted,
    its own ask during `bidding`/`topup`, 0 when `not_contracted`.
  - Docs: the cycle (window, sealed bid, standing offer, contract, waitlist, exit with notice vs disappearance,
    debts, reliability, `q_i`, published offer distribution), the new routes and refusal strings.

- [ ] **Step 1: Write the failing tests** `test_miner_posts_standing_offer`, `test_miner_waits_out_the_window`, `test_not_contracted_skips_job`, `test_expected_pay_contract_price`, `test_rl_miner_no_repost_after_window`.
- [ ] **Step 2: Run** `pytest tests/unit/test_corpus_miner_contracts.py tests/unit/test_rl_task_choice.py tests/unit/test_rl_async_miner.py -q` — FAIL.
- [ ] **Step 3: Implement**, then write the docs section.
- [ ] **Step 4: Run** — PASS; then the full `pytest tests/unit -q` — no regression (compare the failure list with `main` at e67b59a0 if some tests already fail there).
- [ ] **Step 5: Commit** `feat(miner): bid in contract windows; docs for contract pricing`
