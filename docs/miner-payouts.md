# Payouts at J+2 (collector rail)

Most orders pay through the weights: a settled period enters the weights, and Yuma consensus pays it out over the next periods. This is the native rail, and it is unchanged.

An order created on the collector rail (`payout_rail: collector` in the task registry) is paid another way. Its work is verified and settled per period like any other order's. The weights give it no share. Instead, the subnet's collector pays each hotkey what it earned, two UTC days later, by moving alpha stake to the hotkey owner's coldkey. An order chooses its rail when it is created, and never changes it.

What the collector is, what it receives, burns and keeps, why the pay comes two days later, what runs by itself and how anyone checks it: [`collector.md`](collector.md).

## What is owed

Each settled period of a collector-rail order owes each hotkey one obligation per unit type:

- **Amount**: the hotkey's settled share of the period, times the miner alpha per period frozen with the order's price ceiling (`pay.price_ceiling.miner_alpha_per_period`), rounded down to the rao. The share follows the same rules as on the native rail: verified output tokens at the order's price (prompt tokens at the input price when the order prices them, each lease at its own price on an auction). It is never more than the period's budget. Only an order with a price ceiling can be on the collector rail, and only the frozen rate is paid: an amount valued any other way is held for a person. The ceiling is named when the order is declared and no write to the registry changes it after: neither the price per token (output or input), nor how the order is priced, nor the miner alpha per period the price was converted at, nor the day it was set. The registry read on the day of the payout therefore holds the terms of the day of the work. A period is valued at that rate only when its archive records the ceiling's two prices, per output token and per input token (a period priced by auction records no input price, and is compared on its output price); an archive that records another price was not settled under that ceiling: it is not valued, and nothing is paid for it until a person looks. An order's cap can change; another price, mode or rate is another order.
- **Id**: a SHA-256 of (order, period, hotkey, unit type, the entry the period was first settled under). A period settled again later (verdicts that arrived after it was paid) gets one more part, with its own id. Each id is paid once, at the amount first sent.

`reliquary ledger report` computes the obligations from the settled period archives.

## When

- The work of UTC day D is paid at the pass of D+2, at 12:00 UTC. A period's day is the day it ended.
- A period settled after that pass is paid at the first pass after it settles, however old its work.
- On a contract order, a debt you left behind (a leased slot you did not deliver, an exit) is taken from your pay on that same order, never from another order. A debt notice is written when an exit claim resolves (not only at the order's end), and what is left when the order ends is written then; each is taken from that order's pay due more than an hour after it was written, at most half of what you earned on the order in all. What is taken is not transferred to anyone; it is burned. A debt document that cannot be read holds that order's pay it could have taken from until it is repaired. See [`mining-orders.md`](mining-orders.md), "Debts taken from J+2 pay".
- A period that is not settled owes nothing yet. It waits for its audit and is never cancelled. Past 7 days, a person looks at it.
- If one coldkey is owed less than the floor in a pass, the amount waits and adds up until a later pass. The floor is the chain's minimum stake, 0.002 TAO (`DefaultMinStake`), in alpha at the subnet's price at the pass, raised by 25 % for the price to move before the transfer lands. It is never below the chain's transfer minimum, 0.0001 TAO (`DefaultMinTransfer`): the chain refuses a transfer worth less. Each receipt records the floor, in alpha and in TAO, the price and where it was read.
- If the collector's stake is short, the oldest obligations are paid first, and nothing younger is paid before them.
- When the payer signs through a proxy with a delay (see below), the amounts are fixed at the same pass, D+2 at 12:00 UTC, and announced on chain instead of being sent. The transfer lands at the pass of D+3, once the delay has passed: 7,200 blocks, about 24 hours, so a few minutes after 12:00 UTC.

## How you receive it

- The collector sends one `transfer_stake` per coldkey: from the collector's coldkey to the coldkey that owned your hotkey at the end of the period's work. A hotkey sold or swapped later does not move what it earned before.
- A batch is signed by the collector's coldkey, or by a payer account acting as its proxy (`Proxy.proxy`, proxy type `Transfer`), so that the coldkey can stay offline. Either way the stake leaves the collector's coldkey, and the receipt names the payer. The payer holds that one proxy on the coldkey and no other: a pass stops otherwise.
- From 10 % of the unpaid share routed to the collector on, the payer's proxy has a delay of at least 7,200 blocks, and a pass sends nothing otherwise. The payer then announces each batch by the hash of its call (`Proxy.announce`), and executes it once the delay has passed (`Proxy.proxy_announced`). In between, the collector's coldkey can reject the announcement, so the payer's key alone moves nothing without a day's notice on chain. A batch that is withdrawn, or that the chain refuses to execute, has its announcement removed (`Proxy.remove_announcement`) before its obligations are due again: they are then announced anew, and land a delay later.
- The alpha arrives staked on the collector's hotkey, on this subnet, in your coldkey's name. It is yours: move it to your own hotkey (`btcli stake move`) or unstake it (`btcli stake remove`).
- If you later unstake part of it, a remainder below the chain's minimum stake is unstaked with it, as for any stake.

### When the chain refuses your coldkey

The chain refuses a transfer to some coldkeys, and one refused transfer reverts its whole batch. After a failed batch, each of its coldkeys is sent alone at the next pass. After three failures on chain, every obligation of that coldkey is held until a person clears it. The chain refuses a coldkey that:

- is reserved as the destination of an announced coldkey swap;
- has opted out of receiving stake on new hotkeys from others (`AccountRejectsStakingHotkeyGrowth`);
- already stakes on the most hotkeys the chain allows it to receive on from others (128).

To receive: clear the opt-out, or stake once on the collector's hotkey yourself (any amount; a hotkey you already stake on is always accepted). Then ask for your coldkey to be cleared.

## Receipts

Every executed pass that sends or settles a batch publishes a receipt (JSON) under `reliquary/public/payouts/transfers/<day>/`. An index at `reliquary/public/payouts/index.json` lists every receipt, the hash of every paid batch, and every announcement (the call's hash and the block it landed in), with a finalized block read once its receipt and its line were public (`listed_block`). An announced batch is executed only when that index shows its announcement listed less than 600 blocks after it landed, so that what it pays could be read for nearly all of the 7,200 blocks it stood. Otherwise its announcement is removed, nothing is paid, its receipts are published only once it has left the chain, and its obligations are announced again. A receipt lists under `contract_offsets` each obligation due at its pass that a contract debt took from (`obligation_id`, `task_id`, `hotkey`, `doc_id`: the debt document that took it, `gross_rao`: what it earned, `offset_rao`: what the debt took; the transfer pays the net). An obligation the debt took whole is listed there and in no transfer. A receipt lists each transfer (coldkey, amount, obligation ids), and each batch's extrinsic hash, block, events, fee (in TAO) and payer (when a proxy signed). A batch appears in one receipt; after a crash, it can appear in two, and its id and extrinsic hash identify it. A batch that is announced first appears in the receipt of the pass that announced it, under `announced` in the receipts of the passes while it waits, then in the receipt of the pass that executed it. If the pass that announced it stopped before writing its receipt, the next pass, within those 600 blocks, publishes one rebuilt from the payer's journal (`rebuilt_from_journal`), before it executes anything. Each time its `announcement` gives the call's hash, the block the announcement landed in and the block it is executable from.

Anyone can check them, with no credential: `reliquary ledger verify-receipts --base-url <public address of the bucket>` reads the index and every receipt it lists, checks each receipt's totals, paid batches and announcements against its transfers and its index line, that no announced batch was paid before its delay had passed, and finds every paid batch's and every announcement's extrinsic in the block the receipt names (an archive node, `--network`). It exits 1 on any problem.

Any transfer can be checked on chain: find that extrinsic's `StakeTransferred` event, whose fields are (origin coldkey, destination coldkey, hotkey, origin netuid, destination netuid, amount). A batch a payer signed is a `Proxy.proxy` extrinsic, or a `Proxy.proxy_announced` one when it was announced first: its `Proxy.ProxyExecuted` event says `Ok` when the transfers were made. An announcement can be checked while it waits: the payer's entry in `Proxy.Announcements` holds the same call hash as the receipt, with the collector's coldkey as `real`. The event's amount is the TAO value of the stake moved, not the alpha: compare the destinations, and read the alpha from the receipt.
