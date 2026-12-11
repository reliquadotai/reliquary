# Tinker market on the shared pricing layer (plan)

Status: plan, not implemented. Option B of the 2026-12-11 review: the Tinker market keeps its process, its
`JobBoard` and the corpus pay path, and takes the pricing and standing layer that corpus orders and hosted RL
already share (`corpus/token_auction.py`, `corpus/order_contracts.py`, `corpus/miner_standing.py`). A Tinker order
does not become a hosted RL controller: the RL controller's own layer (`LeaseBook`, `QuotaController`,
`RlPayLedger`) assumes miner-chosen prompts, checkpoints `k` and validator-graded rewards, none of which exist here.

## Why

The first Tinker order (2026-12-11, Qwen3.5-9B, DAPO, 5 external miners) showed:

- **Leases ignore the miners' speed.** A fixed rule (60 s + `max_tokens` at N tok/s) expired most leases of a full
  batch: the miners' work unpaid, the jobs queued again, the step slower.
- **Any miner takes any amount.** No allowance per hotkey, no reliability, first come first served.
- **The declared pricing is ignored.** A Tinker entry declares `pricing: auction` (`admin/training.py:393`); the
  market pays every verified token at the ceiling (`tinker_market/spend.py`, `__main__.py:241`).
- **A restart loses everything.** Jobs and leases live in memory; our own restarts charge nothing but lose the
  queue, and the customer's loop fails on the vanished jobs.

## Target behaviour

- Miners post an offer (alpha per Mtoken, capacity). Jobs go to the cheapest offers first, up to each hotkey's
  allowance; a lease is paid the higher of its holder's offer and the price of the moment (`TokenAuction.admit`).
- The budget (jobs leased at once across the market) is the gateway's demand: jobs queued plus leased. Demand comes
  in bursts, one per customer step (async: one step ahead), so the budget follows the queue at once, no thermostat.
- Lease time follows each hotkey's measured delivery time (`lease_seconds`, with the batch `held` correction),
  within a floor and a default sized from `max_tokens`.
- A lease that ends without a submission charges its holder price × mean job tokens, taken back from its next paid
  verdicts (`lease_ended`, `take_debit`). Our outages (validator restart, gateway heartbeat stale) never charge.
- Reliability `r` per coldkey (`Standing`) orders and caps allowances. A sample the customer never trains on counts
  as delivered (the miner delivered it), never as a lapse.
- Jobs and leases survive a market restart.

## Phases

### P1. Persistence and our outages (`tinker_market/jobs.py`, new `tinker_market/store.py`)

- `JobBoard` keeps jobs, leases, `refused_by` and results in a SQLite file in the market's state dir; a restart
  reloads them. Results stay until read or `result_ttl_s`.
- Validator downtime as `LeaseBook.mark_alive` does: silences are recorded and every open lease is extended by them;
  an expiry that lived through one is free and does not mark `refused_by`.
- `outage()`: true while the gateway's heartbeat is stale (`executor_trainer_auth` beat) or after a downtime.
- About 200 lines, tests for reload, extension and free expiry.

### P2. The auction on jobs (new `tinker_market/pricing.py`; `jobs.py`, `ledger.py`, `spend.py`)

- `pricing.py` builds the auction with `job_auction(entry.params, ...)`:
  - `budget`: jobs queued + leased (callback on the board);
  - `holdings`: jobs leased per hotkey;
  - `mean_tokens`: EMA of a job's verified tokens (`observe_tokens`);
  - `state_path`: the market's state dir; market name `tinker|<base model>`.
- `JobBoard.lease` calls `admit(hotkey)` per job (stops at the first refusal or at `LEASE_MAX_SAMPLES`), stores
  `Terms.price` and `Terms.offer` on the job, calls `unreserve` once granted; the lease time is
  `lease_seconds(hotkey, default, held)` with `default` = today's rule.
- Submit: `observe_delivery(hotkey, seconds, offer, tokens)`. Expiry or release: `lease_ended(price, fraction)`
  unless `outage()`.
- `ledger.py`: deliveries get `price` and `offer`; verdict documents get `lease_price` and `lease_debit`
  (`take_debit` on the paid value), which `CorpusPeriodSettler` already pays (`corpus_period_settlement.py:404`,
  `:569-608`). `spend.py` buckets by lease price.
- About 250 lines; tests for admission order, priced verdicts, debt taken back, outage free.

### P3. Miner offers (`routes.py`, `signing.py`, `miner.py`, `cli/main.py`)

- Routes `POST /rl/tinker/ask`, `/rl/tinker/asks` (standing offer), `/rl/tinker/exit`; `GET /rl/auction` returns
  `auction.view()` (as `rl_lease_routes.py:550-644`).
- `mine-tinker --ask-alpha-per-mtoken X --ask-capacity N` posts a standing offer at start and every 10 min.
- Compatibility: a hotkey with no offer is admitted at the ceiling for one release, so today's miners keep working
  until they update (logged; removed after the announcement).
- About 200 lines; tests on signatures and the standing offer.

### P4. Standing (`pricing.py`, `ledger.py`)

- `Standing.reserve` / `note_busy` per lease, so a hotkey's capacity is shared with its other markets
  (`RELIQUARY_AUCTION_STATE_DIR` must be the host's shared dir: check the supervisor's environment).
- Deliveries feed reliability at submit; the Tinker strike rule also feeds `Standing.audited`.
- About 80 lines.

### Later (not in this plan)

- `pricing: contract` (`OrderContracts`): its 120 s sealed window and slow demand limiter do not suit bursts; only
  if the auction proves unstable.
- Pay carry across periods (`RlPayLedger._carry` in the corpus settler) if verdict bursts prove large against a
  72-min period.
- Paying samples the customer never trains on (the gateway verifies them itself): separate change in the gateway.

## Rollout

1. P1 alone: no pay change.
2. P2 to P4 in shadow on a live order: prices, allowances and lease times computed and logged, leases and pay as
   today. Compare with the measured run.
3. Switch, with the miner release and an announcement (offers needed; pay at the price of the moment).

## Risks

- Demand shape: async customers keep one step ahead; a burst at each step start. If allowances lag the burst, the
  first jobs of a step wait. Shadow phase measures it.
- Pay change on running orders: switch only between orders.
- Batch effect on measured delivery times (a lease of 16 jobs submitted job by job): use the `held` correction, or
  the 2026-11-15 failure (`token_auction.py:760`) comes back.
- Shared `Standing` file across market processes: verify `RELIQUARY_AUCTION_STATE_DIR` in deployment.

## Size

About 750 production lines in 8-10 files, 500-700 lines of tests. Production RL controller code untouched.
