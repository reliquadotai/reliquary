# The collector

The collector is one hotkey on subnet 81. It receives the part of the miners' emission that no work earned, which went to the owner's UID and burned until now. From that stake it pays the orders of the collector rail: the amounts are fixed two UTC days after the work and land a day later. What it does not owe is burned. By policy its stake leaves it in those two ways and in no other.

This page is its policy and its state: what it receives, what it pays, what it burns and keeps, what runs by itself, and how anyone checks each of those. How a miner is paid is in [`miner-payouts.md`](miner-payouts.md), how validators route in [`validating.md`](validating.md#the-collector-and-its-tiers), the operator's steps in [`runbooks/collector-payouts.md`](runbooks/collector-payouts.md).

## The keys

| | |
|---|---|
| Hotkey | `5Eejxbwzns7cKuk6SZJHf5bUT315tCfFeD7jsXtSKnPVeA8t`, registered on netuid 81 at block 9,648,271 (UID 142) |
| Coldkey | `5GnNQsWNuFJZuDwwTKA22a178M3ibeiBCVmNHEMq8NooUBbF` |
| In the code | `PAYOUT_HOTKEY`, `PAYOUT_COLDKEY`, `PAYOUT_TIERS` in `reliquary/constants.py` |

- The subnet's team runs the collector. Its coldkey is an account apart from the subnet owner's coldkey: the chain treats every hotkey of the owner's coldkey as the owner's and withholds its incentive, so the collector cannot be one of them. This hotkey is the only one the coldkey holds.
- The coldkey signs the registration, the payer's proxy, a rejection and a burn, and nothing day to day: it stays on a hardware wallet.
- The hotkey signs nothing. It only has to be registered.
- The release pins both keys. A validator gives the collector its share only while that coldkey holds that hotkey. If the hotkey has no UID, is held by another coldkey, or is the owner's, its share goes to the owner's UID and burns, as before (`_resolve_payout` in `reliquary/validator/weight_only.py`).

## What it receives

Each tempo every validator builds the same weights from the settled periods: what each order earned, then the fixed share (10 % of the miners' emission, by verified tokens). What is left is the unpaid share. A tier sends a fraction of it to the collector, from the epoch its block falls in:

| Activation block | Fraction of the unpaid share |
|---|---|
| 9,649,458 | 1 % |
| 9,649,819 | 100 % |

- The rest of the unpaid share, and the part of the fixed share that no token earned, still go to the owner's UID, where the chain burns them.
- Nothing comes out of what miners earn: the orders' weights, the fixed share and the scoring are unchanged.
- A tier is a release, and every validator that computes its weights must run it: one on an older release keeps the unpaid share on the owner's UID, and consensus clips it.
- The chain shows it later than the activation block. Weights are committed, then revealed one epoch later, and the collector's incentive follows once the consensus carries its weight: count two to three epochs from the activation block.

## What it pays

Orders on the collector rail, and nothing else. An order chooses its rail when it is created (`payout_rail: collector` in the task registry) and never changes it. It names its price ceiling then, and never changes that either: the price per token, how the order is priced, and the miner emission the price was converted at stay those of its declaration. Another price is another order. Its cap can change, but the most one of its periods may pay never rises: the cap may be lowered, or move up to the cap the order asked for, and a higher ceiling is another order. The weights give such an order no share; the collector pays it instead:

- to each hotkey, what its verified work earned in each settled period, at the rate frozen when the order was declared;
- fixed one UTC day after the work, normally due at 12:00 UTC and announced at a subsequent pass, on chain; the transfer, one `transfer_stake` per coldkey, lands at a pass of the next day, two days after the work, once the payer's delay has passed;
- with a receipt for every batch.

The rules a miner needs (amounts, timing, the floor, a coldkey the chain refuses) are in [`miner-payouts.md`](miner-payouts.md).

## What it burns, and what it keeps

- What the collector holds beyond what it owes is surplus. What it owes counts the obligations due, the work still awaiting its audit and the batches in flight.
- For each order on the collector rail it keeps three terms, and a dry run of `reliquary ledger burn-surplus` prints them order by order:
  - what the order is owed in detail for its periods before the last 7 days (the audit window, `--unsettled-days`);
  - what the window keeps: what is owed in detail for its settled periods, and each period with no archive yet at the most a period may pay (its period ceiling, the cap its order asked for included, at its frozen rate). The registry refuses any write that raises that ceiling, so work still awaiting its audit is never paid more than a burn kept for it;
  - its periods to come, up to 2 days past now (`--ahead-days`): each at the most one of its periods of the window owed in its archives, paid or not, and at its ceiling while none of them has an archive yet. An order that has ended keeps none.
- The surplus is burned from the collector's own stake (`burn_alpha`), within a daily cap, and each burn has a receipt. A burn never reaches the alpha a miner holds on the collector's hotkey.
- A burn is signed by the collector's coldkey: the payer's proxy cannot burn. It is the one step of the loop that a person signs.
- The automatic path stays disabled until a release pins the burn account and the operator enables it. A daily cycle can announce one surplus transfer after the miners' payments. The automatic move keeps a 1,000 alpha buffer available to miners. The payer requires a recent independent approval for the transfer and checks the surplus again after the 7,200-block delay. The dedicated burner then burns the confirmed credit. Each move has a published receipt and both events can be checked on the chain ([`runbooks/collector-payouts.md`](runbooks/collector-payouts.md#automatic-burn)).
- The collector keeps no reserve of its own. Its stake is not unstaked, sold or sent to anyone but the miners it owes.
- An order that has ended (its task retired or capped at 0 in the registry, or a closing document written) keeps no period to come, and 7 days after its last audited period, with no later archive, keeps only what it is still owed in detail. A retired order is drained by the validator at the cap it held when it was retired, whatever the registry writes since: it is released only once its job's public status also reads `drained`, never while that status cannot be read.
- Limits, as they stand:
  - A late part of a period that has settled is not kept for. It comes from an order's record that no executor could audit: its period settles without it two periods (2 h 24) after its receipt, and its verdict, whenever it comes, is paid in a later part, within what is left of that period's cap. No delay bounds it. It is paid from what the collector holds when it arrives, and may wait a pass.
  - Work awaiting its audit for longer than the window is not kept for either: the pass escalates it to a person (`--escalate-days`, 7), and it is paid the same way.
  - No total per order bounds what is kept: the registry carries none.

## Why a collector

1. **An order is paid what it is worth, once.** The weights pay a share of a pool: one vector for the whole subnet, set once per tempo, smoothed over periods and settled by consensus. An order priced per verified token needs an amount: a rate times the tokens that passed, frozen when the order is priced and paid one time. The collector rail pays exactly that.
2. **The unpaid share becomes the orders' budget.** Until now the part of the miners' emission that no order earned was destroyed every tempo. On the collector it is stake that pays priced orders: the more orders run, the more of it reaches miners and the less is burned.
3. **The subnet's share of TAO emission.** The chain withholds the miner incentive that validators send to the subnet owner's hotkeys, records the proportion (`MinerBurned`), and scales the subnet's share of TAO emission by one minus it. At block 9,648,594 that proportion was 92.8 % on subnet 81, and its TAO emission was 68 rao per block. Routed to the collector, the unpaid share is no longer withheld. This page is what that routing answers to: every alpha the collector receives is paid to a miner for verified work or burned, with a receipt.
4. **A daily plan groups payments by coldkey.** A pass reads the settled periods, and sends one transfer per coldkey in batches of 16. Its cost grows with the number of coldkeys paid that day, not with the number of orders, periods or tokens, and it needs no validator.

## Why two days

The work of UTC day D is due at 12:00 UTC on D+1, and its transfer lands on D+2.

- **The check finishes after the work.** A period owes nothing until it is settled, and it is settled once its audit is. The pass of D+1 comes at least twelve hours after day D's last period, which leaves its audits time to finish before the obligations become due, so that a day's work is paid once and in full. Work settled after its original due time becomes due at the next 12:00 UTC and can be announced by a subsequent pass.
- **A charge can only be taken from pay not yet sent.** A contract charges a lease that was taken and not delivered. That is why a contract order's pay is held, all of it, until its closing is read. Its residual debt is then taken from the same hotkey's obligations on that order written by the closing time, oldest first, at most half of what the hotkey earned on it. What is taken is not transferred: it stays on the collector and is burned with the surplus ([`mining-orders.md`](mining-orders.md), "Debts at the end of an order").
- **Amounts are public before they move.** At a pass of D+1 the payer announces each batch on chain, by the hash of its call, and the receipt of that pass, once published, lists every transfer of the batch. The transfer executes at a pass of D+2, at least 7,200 blocks later. In between, anyone can read both, and the collector's coldkey can reject the announcement. The payer's key alone moves nothing without a day's notice on chain.

## What runs by itself

| Step | Done by | A person |
|---|---|---|
| Routing the unpaid share | every validator's weight setter, in the same epoch | no |
| What is owed | computed from the settled period archives (`reliquary ledger report`) | no |
| Paying | a payer account that holds one `Transfer` proxy on the collector's coldkey, with a delay of at least 7,200 blocks (about 24 hours). Its key is to sit behind a signing service that signs announced batches only, within ceilings per batch, per day and open at once | no: a pass on a timer (`reliquary ledger pay-auto`) announces what is due and executes what is past its delay. Obligations normally become due two UTC days after the work, at 12:00 UTC. The repository's timer runs the pass at 12:10 and 13:40 UTC (`docker/reliquary-payout.timer`). A plan above the amount the pass may announce alone waits for a person |
| Receipts | published by the same pass (`reliquary ledger publish`). The unattended pass executes a batch only if the public index records proof of publication less than 600 blocks after the announcement. Otherwise, once the deadline passes, it withdraws the standing announcement and can announce it again after the withdrawal is final | no |
| Watching the announcements | an hourly check outside the payer's machine (`.github/workflows/payout-watch.yml`): the proxies of the collector's coldkey, the payer's announcements against the published receipts, and each announced batch against a plan it recomputes from the period archives. A second workflow reports when the watch has stopped observing | no |
| Rejecting a batch | the collector's coldkey, during the delay | yes, and only to stop something |
| Burning the surplus | the collector's coldkey | yes: the one signature of the loop |

This table is how the loop is built. The paying pass, its receipts and the watch are in the code and not in service yet: "State" says what runs today.

## State

Updated with each step. On 2026-12-04 (UTC), at block 9,651,206:

- **Routing**: released in commit `579f9d2`, and both tiers are in effect (1 % from block 9,649,458, 100 % from block 9,649,819). `MinerBurned(81)` is 0.3 %, from 92.8 % at block 9,648,594, and the collector's hotkey holds 214.2 alpha.
- **Orders on the collector rail**: none. The admin can declare one (`payout_rail: collector`) once its deployment confirms that every validator's weight setter gives the rail no weight. Nothing is owed, and no two-day count is running: it starts with the first work period of the first order created on the rail.
- **Payer**: `5CiWjNaE54U8A47g4LbP4PzYkf7VxmMuKftNw7foqfyX2zP8` holds the one proxy on the collector's coldkey, of type `Transfer`, with a delay of 7,200 blocks. It is not in service: its signing service is not running and the account holds no TAO, so it has announced nothing and cannot. The signing service, the pass and the watch are in the code; the pass is not installed.
- **Watch**: its two workflows are on `main`, and no scheduled run has happened yet. It has run once, by hand, at block 9,650,024, and raised the alert it should: a proxy on the collector's coldkey while the watch is not yet told who the payer is (issue #667, open until it is).
- **Receipts**: none. Their public address is written here with the first one.
- **Burns**: none.

Until a payer is in service the collector only receives: its stake grows and nothing leaves it.

## How to check

1. **What it receives and holds.** Read-only, with no wallet:
   ```
   reliquary ledger collector-status --collector-hotkey 5Eejxbwzns7cKuk6SZJHf5bUT315tCfFeD7jsXtSKnPVeA8t --collector-coldkey 5GnNQsWNuFJZuDwwTKA22a178M3ibeiBCVmNHEMq8NooUBbF
   ```
   It prints `MinerBurned`, the hotkey's UID, the coldkey that holds it (flagged if it is the owner's), its incentive, its emission of the last epoch and its stake. Each validator's weight on its UID is in `SubtensorModule.Weights` once revealed, one epoch after it was committed.
2. **Who can move its stake.** `Proxy.Proxies(<collector coldkey>)` lists every proxy on the coldkey. The policy allows one: the payer, of type `Transfer`, with a delay of at least 7,200 blocks.
3. **What is about to be paid.** `Proxy.Announcements(<payer>)` holds each announced batch during its delay, with the collector's coldkey as `real`. Its call hash is the one in the receipt.
4. **What was paid and burned.** With no credential:
   ```
   reliquary ledger verify-receipts --base-url <public address of the receipts>
   ```
   It checks every receipt against itself and its index line, that no announced batch was paid before its delay had passed, and finds each extrinsic in the block its receipt names. It exits 1 on a problem, and 5 (`INCOMPLETE`) when there is none but a block it names could not be read: that check is not complete. On chain, a payout is a `StakeTransferred` event from the collector's coldkey, and a burn an `AlphaBurned` event.
5. **What is owed.** The amounts come from the settled period archives, the documents every validator reads to set its weights. A validator can recompute them: `reliquary ledger report` (read-only).
6. **That nothing else left.** Every permitted outflow must have a receipt. Any account can submit the execution of an announced payment after its delay. The signing service limits the calls and amounts it signs. The independent watch checks those transfers against what is owed, and the collector's coldkey can reject a batch during the delay. An exit with no receipt breaks this policy. The chain does not enforce it: a `Transfer` proxy can send the coldkey's stake to any account, and its free TAO. What shows a breach is this check.
