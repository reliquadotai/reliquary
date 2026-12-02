# Collector payouts: running the payer

For whoever runs `reliquary ledger pay`. It covers who signs a pass and how a day goes when the payer's proxy has a delay. What miners are told is in [`docs/miner-payouts.md`](../miner-payouts.md). The collector's keys, the tiers and the surplus burn are not covered here yet.

Every real transfer is the owner's go: a dry run first, then `--execute` with `--confirm-rao` and `--confirm-plan` set to the total and the plan digest the dry run printed. Anything else sends nothing.

## Who signs

- **The collector's coldkey**, with no `--payer`: its wallet signs each batch.
- **A payer account**, with `--payer <account>`: it holds one `Transfer` proxy on the collector's coldkey, and no other proxy there. The coldkey can stay offline; the stake still leaves it. The journal belongs to the payer (`journal-init --payer`), and follows the payer's nonce.
- **A payer whose proxy has a delay**, with `--payer-delay <blocks>` as well: it announces each batch, and executes it once the delay has passed. From 10 % of the unpaid share routed to the collector on, a pass sends nothing unless that delay is at least 7,200 blocks (24 h), named with `--payer-delay 7200`.

The payer needs free TAO for its fees and, with a delay, for the deposit the chain reserves per announcement and returns when it is executed or removed.

## A day with a delay

1. **The pass of D+2, 12:00 UTC, announces.** Run the dry run, then `--execute --confirm-rao ... --confirm-plan ...`. This is where the go is given: the amounts and destinations are fixed in the announcement. The receipt lists each batch's `announcement.call_hash`; the payer's entry in `Proxy.Announcements` holds the same hash.
2. **The next day's pass executes.** `--execute` alone, with no confirmation, executes every announced batch that is past its delay and due: its plan was confirmed when it was announced. The same pass then announces what became due, which does need its confirmation.
3. **A pass waits at most `--wait-seconds` (600) for the end of a delay.** An announcement lands a little after its pass began, so the next day's pass, run at the same time, finds it a few blocks short and waits. If it is short by more than that, the batch is left to the next pass: with one pass a day the transfer would land a day late, so schedule a second pass later the same day.
4. **Publish the receipts** (`reliquary ledger publish --execute`) after each pass that sent anything: a pass stops while a paid batch of an earlier one is not in the public index.

## Stopping a batch before it is paid

- `reliquary ledger withdraw <batch> --reason ...`: the next pass that executes removes the announcement (`Proxy.remove_announcement`, signed by the payer); the batch's obligations are due again once that landed, and are announced anew.
- The collector's coldkey can reject an announcement itself (`Proxy.reject_announcement`). The pass then finds it gone and stops: read the chain, then `reliquary ledger settle <batch> --not-landed --evidence ...`.

## When a pass stops

- **An execution the node refuses into its pool** leaves the batch announced. Every pass tries it again first and stops before announcing anything new, until the cause is fixed or the batch is withdrawn.
- **An execution the chain refuses** (the proxy was removed, the announcement no longer fits) marks the batch to be withdrawn: the next pass removes its announcement.
- **An announcement gone from the chain** that the journal neither executed nor removed waits on a person: it was rejected, or another account executed it. `settle --landed` if the transfers were made, `--not-landed` if not.
- **An announcement the journal does not know**, standing on the collector's coldkey under the payer's name: the payer's key was used outside the journal, or the announcement outlived a proxy. Nothing is sent while one is left. The collector's coldkey rejects it.
- **A batch stopped at its announcement** cannot be settled as landed: an announcement pays nothing. Withdraw it.

Only change the delay of the payer's proxy, or give a proxy back to a key, once that key has no announcement left: an announcement outlives the proxy it was made under and is executable again under the next one.

## Batch size

A batch holds 16 transfers by default. Under `Proxy.proxy_announced`, 16 transfers declare about 56 % of what one extrinsic may weigh at runtime spec 497, and 28 about 99 %. A batch is cut to 90 % of the limit, which is 25 transfers.
