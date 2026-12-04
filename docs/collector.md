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

Orders on the collector rail, and nothing else. An order chooses its rail when it is created (`payout_rail: collector` in the task registry) and never changes it. The weights give such an order no share; the collector pays it instead:

- to each hotkey, what its verified work earned in each settled period, at the rate frozen when the order was priced;
- fixed two UTC days after the work, at the pass of 12:00 UTC, and announced on chain; the transfer, one `transfer_stake` per coldkey, lands at the pass of the next day, once the payer's delay has passed;
- with a receipt for every batch.

The rules a miner needs (amounts, timing, the floor, a coldkey the chain refuses) are in [`miner-payouts.md`](miner-payouts.md).

## What it burns, and what it keeps

- What the collector holds beyond what it owes is surplus. What it owes counts the obligations due, the work still awaiting its audit and the batches in flight.
- For each order on the collector rail it also keeps a bound: every work period since the order's first, at the most a period may pay, less what was paid for it. The larger of the bound and of what the order is owed in detail is kept. A late part of an old period is then funded whenever it comes.
- The surplus is burned from the collector's own stake (`burn_alpha`), within a daily cap, and each burn has a receipt. A burn never reaches the alpha a miner holds on the collector's hotkey.
- A burn is signed by the collector's coldkey: the payer's proxy cannot burn. It is the one step of the loop that a person signs.
- The collector keeps no reserve of its own. Its stake is not unstaked, sold or sent to anyone but the miners it owes.
- A limit today: the bound goes down only when a payment is reconciled on the chain. A period that paid less than its ceiling keeps the difference, and an order that has ended keeps counting its periods, because no rule yet says an order is closed. That part stays on the collector, unburned and unspent.

## Why a collector

1. **An order is paid what it is worth, once.** The weights pay a share of a pool: one vector for the whole subnet, set once per tempo, smoothed over periods and settled by consensus. An order priced per verified token needs an amount: a rate times the tokens that passed, frozen when the order is priced and paid one time. The collector rail pays exactly that.
2. **The unpaid share becomes the orders' budget.** Until now the part of the miners' emission that no order earned was destroyed every tempo. On the collector it is stake that pays priced orders: the more orders run, the more of it reaches miners and the less is burned.
3. **The subnet's share of TAO emission.** The chain withholds the miner incentive that validators send to the subnet owner's hotkeys, records the proportion (`MinerBurned`), and scales the subnet's share of TAO emission by one minus it. At block 9,648,594 that proportion was 92.8 % on subnet 81, and its TAO emission was 68 rao per block. Routed to the collector, the unpaid share is no longer withheld. This page is what that routing answers to: every alpha the collector receives is paid to a miner for verified work or burned, with a receipt.
4. **One pass a day pays everything.** A pass reads the settled periods, and sends one transfer per coldkey in batches of 16. Its cost grows with the number of coldkeys paid that day, not with the number of orders, periods or tokens, and it needs no validator.

## Why two days

- **The check finishes after the work.** A period owes nothing until it is settled, and it is settled once its audit is. Two days leave the audit time to finish before the pass, so that a day's work is paid once and in full. Work settled later is paid at the first pass after it settles.
- **A charge can only be taken from pay not yet sent.** A contract charges a lease that was taken and not delivered. The two unpaid days are the pay such a charge can be taken from. No charge is netted yet: today the payer holds the obligations of a contract order until its debts are reconciled ([`mining-orders.md`](mining-orders.md), "Debts in the period archives").
- **Amounts are public before they move.** At the pass of D+2 the payer announces each batch on chain, by the hash of its call, and the receipt of that pass, once published, lists every transfer of the batch. The transfer executes at the pass of D+3, 7,200 blocks later. In between, anyone can read both, and the collector's coldkey can reject the announcement. The payer's key alone moves nothing without a day's notice on chain.

## What runs by itself

| Step | Done by | A person |
|---|---|---|
| Routing the unpaid share | every validator's weight setter, in the same epoch | no |
| What is owed | computed from the settled period archives (`reliquary ledger report`) | no |
| Paying | a payer account that holds one `Transfer` proxy on the collector's coldkey, with a delay of at least 7,200 blocks (about 24 hours) | today a person confirms each pass; the pass that runs alone is in review (#653, #658) |
| Receipts | published after each pass (`reliquary ledger publish`) | today a person runs it; in review with the pass that runs alone |
| Watching the announcements | a scheduled check outside the payer's machine | no; in review (#659) |
| Rejecting a batch | the collector's coldkey, during the delay | yes, and only to stop something |
| Burning the surplus | the collector's coldkey | yes: the one signature of the loop |

## State

Updated with each step. On 2026-12-04, at block 9,648,627:

- **Routing**: released in commit `579f9d2`. 1 % from block 9,649,458, 100 % from block 9,649,819.
- **Orders on the collector rail**: none. Nothing is owed, and no two-day count is running: it starts with the first work period of the first order created on the rail.
- **Payer**: none. No account holds a proxy on the collector's coldkey, so only the hardware wallet can move its stake.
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
   It checks every receipt against itself and its index line, that no announced batch was paid before its delay had passed, and finds each extrinsic in the block its receipt names. On chain, a payout is a `StakeTransferred` event from the collector's coldkey, and a burn an `AlphaBurned` event.
5. **What is owed.** The amounts come from the settled period archives, the documents every validator reads to set its weights. A validator can recompute them: `reliquary ledger report` (read-only).
6. **That nothing else left.** Every exit of the collector's stake is an extrinsic signed by its coldkey or by its proxy, and each is in a receipt. An exit with no receipt breaks this policy. The chain does not enforce it: a `Transfer` proxy can send the coldkey's stake to any account, and its free TAO. What holds the payer to the amounts owed is its signing service (in review, #653) and the day's notice on chain. What shows a breach is this check.
