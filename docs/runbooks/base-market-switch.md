# Switching a base to its per-base market

One market process serves every Tinker order of a base (`reliquary/base_market`); nothing serves an active one of
a base that is not listed. Eval and batch orders on a base market, with uploaded adapters:
[base-market-eval-batch.md](base-market-eval-batch.md); agentic orders played by its orchestrator:
[base-market-agentic.md](base-market-agentic.md).

## Settings (on the RL supervisor host)

| Variable | Meaning |
|---|---|
| `RELIQUARY_BASE_MARKETS` | comma list of base model ids served by a per-base market, e.g. `Qwen/Qwen4-35B-A3B` |
| `RELIQUARY_BASE_MARKET_PAY` | `shadow` (default) or `on` |
| `RELIQUARY_BASE_MARKET_BATCH_LIMIT` | `enforce` (default): an operator holds what it delivers in the time a job should take, a job counts for its real length, whoever holds the least for its size is served first (customers' jobs: of customers' jobs only), sizes measured over the last 30 minutes so that they add up across hotkeys and coldkeys (with `RELIQUARY_BASE_MARKET_PAY=shadow`, the limit and the order apply to the base task's jobs only, the real length to all); `observe`: measured and logged every 10 min (`holds (observe)`), leases unchanged; `off` |
| `RELIQUARY_BASE_MARKET_CEILING_USD` | ceiling in USD per million work units; unset: the lowest `max_price_usd_per_mtoken` of the base's orders |
| `RELIQUARY_ROUTING_STRIKES` | `enforce` (default), or `observe`: routing window failures are logged and counted (`routing_strikes_observed`), not struck |
| `RELIQUARY_BASE_MARKET_COMPAT_UNTIL` | epoch seconds; before it all miners are served alike, at the ceiling without a USD offer; from it, customers' jobs go to the lowest price first, by steps of 0.01 USD, among miners with verified work |

`usd_per_alpha` and the miners' alpha per period come from the orders' registry params.

## Steps

1. **Shadow.** Set `RELIQUARY_BASE_MARKETS` and leave `RELIQUARY_BASE_MARKET_PAY` unset. Restart the RL supervisor.
   The base's tasks now map to one port in the front's map file (`/rl/tasks` lists them with `auction.base`).
   - Pay is as before: verdict documents without `lease_price`, counted in tokens, split under each order's cap.
   - Check: `GET /rl/<task>/market` answers; gateway pods keep sampling; `GET /rl/<task>/trainer/tinker/config` per order.
2. **Miner release.** Announce the `mine-tinker` release with `--usd-per-munits` and the compat date. Set
   `RELIQUARY_BASE_MARKET_COMPAT_UNTIL` to that date.
3. **On.** After miners post USD offers, set `RELIQUARY_BASE_MARKET_PAY=on` and restart the supervisor.
   - Each lease is paid its miner's own offer per work unit, on the collector rail, bounded by the ceiling.
   - Check the first settled archive of each order: `pricing` and `payout_rail: collector`, rewards = units x each lease's price.
   - The registry says which periods the collector pays (`payout_rail_from`), the order's first one included. What was
     delivered before the switch carries no price: it is paid under the order's cap, and nothing when settled with work that has one.
4. **From the compat date** the lowest price comes first ([Offers](../mining-tinker.md#offers)). Evaluations and batches
   are kept for the cheapest miners that are enough to do them in time; `targets` in `GET /rl/market` shows when each
   order should be done (`at`), the pace it needs and whether it is `late`, open to every miner. 128 of an order's jobs
   are queued at any time, however many are leased. The base task is open to all.

The deadline an order is given at intake (15 minutes, or three times the fleet's time for all the work if that is longer)
is set by the admin service: deploy it too.

At any date, a miner's record of delivered work counts too ([Leases](../mining-tinker.md#leases)). The records are saved
with the offers. A miner that starts a pause is logged: `let its customers' jobs go N times in a row: it pauses`. The
pause counts from the end of the first of those leases: one already over when another miner delivers the jobs is not
logged.

## Rollback

- Pay: set `RELIQUARY_BASE_MARKET_PAY=shadow` and restart.
- Image: one from before the offers-first rule refuses every miner without an offer once the compat date has passed.
  To put it back after that date, set `RELIQUARY_BASE_MARKET_COMPAT_UNTIL` to a later one in the same restart.
- Image: one from before the records of delivered work starts, but drops them the first time it saves its state. The
  miners then start again from an empty record; offers and verified work stay.

## Taking a base off the list

1. Stop its new orders on the platform, then wait until none is active: from the next restart on nothing serves an
   active order of the base (the supervisor logs `is on no base market; not started`). Wait for its agentic orders to
   be `drained` too (`GET /corpus/jobs/<job>/status`): a market of an unlisted base opens no sandbox session.
2. Remove the base from `RELIQUARY_BASE_MARKETS` and restart the supervisor. The base's market still runs while a
   retired order's bill is not final, then stops: about 80 min after the last one retired.

The supervisor logs `its bill is still not final` every hour for an order retired more than a day ago. The platform
charges a training order, and gives the rest back, only once `GET /admin/v1/training/<task>/spend` says `final`.

## Gate (phase 1)

One managed LoRA RL order through the base market, in `shadow` then `on`, next to the same order on a per-order
market: sample throughput and admitted rate are no lower over 1 h. Results go to the lab, not this repo.
