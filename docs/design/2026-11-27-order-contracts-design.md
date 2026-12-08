# Order contracts: sealed bids before the task, pay as bid, committed miners

Status: draft 2026-11-27, not approved. Replaces the merit-order auction (`docs/design/2026-11-17-lease-allocation.md`)
for every leased task: batch and eval orders (`corpus/token_auction.py`, `corpus/lease_allocator.py`,
`corpus/draw_leases.py`) and RL tasks (`validator/rl_auction.py`). One release covers both.

## 1. Why

Miners should earn the most by doing what the product needs: cheap tokens, orders that finish, customers served on
time. The merit-order auction does not get there:

- **Bidding 0 is the dominant strategy.** The clearing price is set by others (a quantile of recent deliveries), so a
  zero bid is served first and paid the market price. 2026-11-18, 9B order `14401f87`: three hotkeys at 1e-6 alpha/M
  delivered 72-78 % of the volume.
- **The price is manipulable because it is recomputed all the time.** The two-key exploit (2026-11-16), a coldkey
  with 36 hotkeys cycling five offers within one order, the price flipping between the ceiling and ~0 when `k` moves
  (2026-11-24, 2026-11-26).
- **Orders do not finish.** Miners leave the end of an order; its last 1 h leases lapse (MoE eval `03628c19`,
  2026-11-17: one hotkey let 240+ leases lapse in 15 min).
- **A slow audit card cuts leases abruptly**, through `k` and the budget thermostat.

## 2. Goals, non-goals, anti-goals

Goals:

- a price per miner that only that miner sets, fixed before the work starts;
- every order completes, including its tail, and a miner who leaves is replaced without stalling it;
- leases that do not jump when the audit card has a bad minute;
- reliability rewarded through allocation, not cash;
- an audit share per miner that falls with trust, never with load;
- the same mechanism for batch, eval and RL, switchable per task.

Non-goals (this release):

- customer deadline choice, a "fast" mode, quotes computed from the offers, warm audit cards (V2, section 13);
- the J+2 delayed pay (grizz, PRs #595/#597/#598): this design only writes debts where the ledger can read them;
- the on-chain availability share and the background task;
- changes to the platform or to the customer price (it stays at the ceiling).

Anti-goals (a failure even if it works):

- any rule where one miner's offer changes another miner's pay;
- protecting expensive or rented GPUs: only the cheapest should survive (user decision 2026-11-02);
- charging miners for our outages (audit card, judge, trainer, controller);
- a penalty so harsh that disappearing is cheaper than announcing an exit.

## 3. Approaches considered

| | Approach | Trade-off |
|---|---|---|
| A | Change `TokenAuction` in place | Keeps plumbing and tests; the class already carries several generations of rules (shadow, moment price, steer); no per-task switch. |
| **B (chosen)** | New shared core next to it, same interface, selected per task by a pricing mode | One core for orders and RL; per-task switch and rollback; old auction removed once this one is validated. Two systems live side by side for a while. |
| C | One core for orders and the RL quota (`rl_lease_quota`) rewritten together | Too large; the RL auction already reuses `TokenAuction`, so B covers RL without it. |

## 4. Shape

```
reliquary/corpus/order_contracts.py   # the core: window, selection, contracts, waitlist, exits, debts
reliquary/corpus/miner_standing.py    # reliability and audit share per coldkey, shared by orders and RL
adapters                              # demand: audit pace (orders) or trainer buffer (RL)
```

- Pricing mode `contract` (registry param `pricing`, beside `auction`). A task created with it gets an
  `OrderContracts` object in place of `TokenAuction`; everything else keeps its current mode.
- `OrderContracts` exposes the calls the order control and `rl_auction` make today: `post_ask`, `admit`,
  `lease_seconds`, `observe_delivery`, `lease_ended`, `take_debit`, `refund_debit`, `debt_alpha`, `view`, `snapshot`,
  `restore`. Callers change only where the behaviour differs (the window, exits).
- Reused as is: `SpeedBook` (per-hotkey speed), the first verdict, coldkey resolution (`CorpusAuditor._operator`),
  state persistence under `RELIQUARY_AUCTION_STATE_DIR`.

## 5. The auction, before the task

1. **Announcement.** When a task opens, `/corpus/jobs` (orders) or the RL task view lists it as `bidding` with: model,
   task kind (single turn, long thinking, agentic), volume (tokens, or steps x groups for RL), price ceiling, end of
   the window. Other miners' offers are never shown.
2. **Window.** `CONTRACT_WINDOW_SECONDS` (default 120). A miner posts a sealed offer for this task:
   `(alpha_per_mtoken, capacity)`; capacity in slots (orders) or groups in flight (RL). A later post in the window
   replaces its earlier one. Offers above the ceiling are refused.
3. **Standing offers as the default bid.** A miner with a standing offer for the market (`market_key`: model plus
   turn or episode; for RL the env's market) that posts nothing in the window is counted at its standing offer. Bots
   need no action per task; a window never opens empty when standing offers exist. *(Builder call.)* Standing offers
   are posted on a new route per market (`POST /corpus/asks`, `POST /rl/asks`), live until replaced or withdrawn
   (no 1 h TTL), and are stored with the shared standing state (section 9).
3b. **One GPU, one capacity.** A coldkey's declared capacity per market is global, not per task. The slots it holds
   across all its active contracts never exceed it: a window only counts what is left free. A miner is never
   contracted twice for the same GPUs. *(Builder call.)*
4. **Close.** Offers are frozen for the life of the task (orders) or the training (RL). Selection runs (section 6),
   contracts are written, the waitlist is kept, the task opens its leases.

## 6. Selection

Rank by adjusted price, cheapest first:

```
adjusted_i = offer_i x (1 + (1 - r_i)) + q_i x audit_cost_per_token
```

- `r_i`: reliability of the miner's coldkey (section 9). `q_i`: its audit share (section 10).
- `audit_cost_per_token`: card cost per hour over its measured audited tokens per hour, per model (a table value
  until measured).
- Walk the ranking and give each miner `min(capacity_i, cap_i)` until the needed rate is covered (orders: section 7,
  RL: section 8). A partial award preserves the miner's declared capacity at its contract price. When more slots
  are needed, the available remainder ranks alongside the waitlist. A standing offer must still cover any addition.
- `cap_i`: 1.5 x what the coldkey delivered over the last 7 days, never under `NEW_COLDKEY_SLOTS`. A coldkey's
  capacity is the sum over its hotkeys.

A contract holds: task, hotkey, coldkey, price (its own offer), committed slots or groups, start time, state
(`active`, `releasing`, `exiting`, `ended`).

## 7. Orders: leases paced on the card's average

The card sets the average pace; the audit queue absorbs the jolts.

```
needed_rate = min( sum of contracted miners' measured rates,
                   n_cards x A_avg / q_avg + (queue_target - queue_now) / tau )
```

- `A_avg`: audited tokens per busy second, EWMA over ~20 min. `q_avg`: token-weighted mean of the contracted
  miners' `q_i`. `tau` ~15 min. The queue is bounded (`QUEUE_MAX_CARD_SECONDS`, default 1800 s of card work).
- A short slowdown (judge stall, a burst of long records) grows the queue, leases do not move.
- A lasting change moves the needed rate by at most 10 % per 5 min, with a ±10 % dead band. Going down releases the
  dearest contract first (state `releasing`: no new leases, held ones finish, no penalty). Going up ranks unused
  capacity from existing contracts at their frozen prices with the waitlist at its own prices. A top-up opens for
  the remaining shortfall. An order with no slots left has no demand for additional contracts.
- Several orders on one model share the card through the existing `MarketPace` split (deadline floor, surplus to
  the order closest to done); a `contract` order takes its needed rate from its share, exactly like an `auction`
  order does today, so both modes can run on one card without promising it twice. *(Builder call.)*
- Second card: the current rule (sustained backlog) or by hand. Rule for any future automation: reinforce what
  limits (`remaining tokens / miner rate` vs `remaining audit / card rate`).

## 8. RL: the same miners for the whole training

- One window before the training starts. The contracted miners stay until the training ends (deadline, `max_steps`
  or `max_tokens` reached, task retired).
- No price change during the training, no new entrant replacing a contracted miner. The only change to the set is a
  replacement when a miner exits (section 11), taken from the waitlist.
- Demand stays the current one, smoothed: `(share x batch_groups x lag_target - buffered) / yield` per env. Each
  contract's slots are scaled down when the trainer needs less (every miner keeps its place) and back up to its
  committed capacity when it needs more.
- Top-up on shortfall only: when every contracted miner runs at its committed capacity and the trainer has waited
  for groups for `TOPUP_AFTER_SECONDS` (default 900), the next miner on the waitlist joins at its own offer; with an
  empty waitlist a short window (`TOPUP_WINDOW_SECONDS`, default 120) opens for the missing rate only. No contracted
  miner is ever replaced while it holds its contract. The same rule applies to orders when demand rises with an
  empty waitlist.
- Commitment counts submitted groups, never trained ones: a group out of zone is not the miner's fault.
- Pay unit stays the RL one (price per million matched tokens).
- RL gets contracts, the waitlist, exits and reliability in this release. The audit share `q_i` stays orders-only:
  RL audits out-of-zone groups and the draw, not a sampled share. The RL debt cap is the miner's accruals on the
  task not yet settled. *(Builder call.)*

## 9. Reliability per coldkey

```
r = (delivered + R_PRIOR_DELIVERED) / (committed + R_PRIOR_COMMITTED)     # defaults 8 M / 10 M tokens: prior 0.8
```

- `committed` = contracted rate x active time, nothing after we release a contract. `delivered` = accepted tokens.
- A disappearance counts all committed volume left as not delivered; an announced exit counts only the notice not
  honoured.
- Both counters halve every 7 days. Our outages add nothing to either.
- Shared by orders and RL: one standing file per validator host under `RELIQUARY_AUCTION_STATE_DIR`, written under
  a file lock, read by both the corpus and the RL validator processes. RL resolves hotkeys to coldkeys from the
  metagraph like the auditor does. *(Builder call.)*

Audit failures are not in `r`: they keep their current path (forfeit, stake rules, ban).

## 10. Audit share per coldkey

Fixed by trust and by what the miner has to lose; never by the card's load.

```
q_i = max( Q_MIN,
           Q_MIN + (1 - Q_MIN) x exp(-clean_audited_tokens_i / Q_T0),
           Q_LAMBDA x record_value / held_i )
```

- New coldkeys start at 1 (or the order's `q` if higher). `Q_MIN` default 0.02.
- This system only ever runs with the J+2 ledger, so `q_i` is enforced in this release, not only priced in the
  ranking. `held_i` = the coldkey's obligations not yet paid out (#595).
- Enforced by the auditor: each lease carries its holder's `q_i`, frozen when the lease is taken. Everything that
  reads the job's `AuditParams.q` today reads the lease's `q_i` instead: `drawn()`, the 1/q hold-back, the stake
  checks, and the published draw record, which states `q` per lease so a miner can still check its own draw.
- Until the ledger is wired on this branch, `held_i` is unknown and the third term is replaced by the order's `q`:
  `q_i = max(trust term, order q)`: never below today's `q`, so nothing is audited less before the ledger is there.
  *(Builder call.)*
- A coldkey's unaudited volume never exceeds what it has held. When one is caught, all its unaudited records since
  its last clean audit are voided.
- Orders whose own `q` is 1 (evals that audit everything) stay at 1.

## 11. A miner leaves a task

Two cases:

- **Announced exit.** The miner calls `exit` with a notice (`EXIT_NOTICE_SECONDS`, default 600). During the notice it
  gets no new leases and finishes the held ones.
- **Disappearance.** Its leases lapse, or its measured rate stays under 50 % of its contract for
  `DISAPPEAR_SECONDS` (default 900) outside our outages.

Then:

1. Its held leases are taken back; lapsed ones go back to the pool. Leases last `max(300 s, 2 x median delivery)`,
   not 1 h.
2. Candidates from the waitlist and available capacity from live contracts fill the hole in adjusted-price order.
   Each miner keeps its own price. Existing reservations and the shared capacity limits still apply. A new window
   opens for the remaining shortfall on orders.
3. The leaver owes `max(0, replacement_price - own_price) x committed volume left`, capped by what it has held.
   *(Builder calls.)* `committed volume left` = its contracted rate x the remaining time, where the remaining time is
   the order's remaining tokens over its total contracted rate, and for RL a fixed horizon `EXIT_HORIZON_SECONDS`
   (default 7200). `replacement_price` = the volume-weighted price of what filled its slots within 30 min; slots
   left unfilled because the needed rate fell cost 0; slots left unfilled because nobody was available cost the
   ceiling.
4. A disappearance adds `LAPSE_PENALTY` per lapsed lease.
5. Its delivered work stays paid, minus this debt.
6. Its reliability drops (section 9).

An announced exit costs the replacement only; a disappearance costs the replacement, the lapses and the reliability.

## 12. Tail of an order

- Short leases (section 11) are the main fix.
- When a lease lapses within the last `TAIL_SHARE` (default 2 %) of an order, its prompt goes to the two fastest
  reliable contracted miners; the first valid answer completes it and is the one delivered and counted; the
  second, if valid and on time, is paid at its price but not delivered. The customer is billed once; the extra pay
  is ours. *(Builder call.)*

## 13. Pay, debts and publication

- Every lease is paid its holder's own price; no market price, no moment price, no quantile.
- Debts stay recorded per hotkey on the existing `take_debit` path and are taken from its next accruals. The
  settlement also writes `debts_by_coldkey` (alpha, per coldkey, with the task and contract ids) into the period
  archive. Its exact schema is to be agreed with grizz before #595 is finalized. *(Builder call.)*
- Imputing a debt on obligations still held (a miner that never comes back) belongs to the J+2 ledger; grizz is to be
  told before #595 is finalized.
- When a task ends, its view publishes the distribution of accepted offers (min, median, max, count) and the number
  of exits; never individual offers.

## 14. Restart and persistence

- Contracts, the waitlist, frozen offers, reliability and debts are saved with the auction state and restored on
  restart. A restart is our outage: no lapse during it counts against anyone.
- A window interrupted by a restart reopens for its full length.

## 15. Rollout

1. Shadow: compute the selection on live orders under `auction`, log it, change nothing.
2. One internal order (drills) on `contract`; then one RL task on our account.
3. Customer orders, model by model.
4. Remove the merit-order code once no task uses `auction`.

Miners need: the window in `/corpus/jobs` and the RL task view, a per-task `post_ask`, `exit`, and docs in
`docs/mining-orders.md`. `corpus mine` follows orders already; it learns to bid in the window from its standing
offer.

## 16. Left to the builder

Constant defaults beyond those named above, module boundaries inside the core, log and metric names, the exact
view fields, test layout.

## 17. Later (V2 and beyond)

- Planner: finish time `T(n) = max(N / R, W / (n x A)) + tail`, with `W = sum(q_i x tokens_i)`; choose miners and
  cards before the start; customer "standard" and "fast" presets; quotes from the offers; warm cards; late refunds.
- J+2: debts imputed on held obligations (grizz).
- On-chain availability share and a pre-emptible background task.
