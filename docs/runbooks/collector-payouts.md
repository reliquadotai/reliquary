# Collector, surplus burn and J+2 payouts: owner runbook

For the subnet owner and whoever runs `reliquary ledger`. The steps below set up the collector, route the unpaid miner share to it in tiers, burn its surplus, and pay collector-rail orders at J+2. What miners are told is in [`docs/miner-payouts.md`](../miner-payouts.md). No step puts a secret in a file or on a command line: a wallet asks for its password when it signs.

Every real transfer or burn is the owner's go: a dry run first, then `--execute` with `--confirm-rao` set to the exact amount the dry run printed (and, for a payout, `--confirm-plan` set to the plan digest it printed). Anything else sends nothing.

One command runs with no person, on a timer: `reliquary ledger pay-auto` (section 5, "A day with no person"). The owner's go is then given once, as two ceilings: what a pass may announce, and what the signing service signs in a day. It only announces, through a payer whose proxy has a delay of 7,200 blocks, and a burn never runs that way.

## What runs where

- **Routing**: the weight setter gives the collector a fraction of the unpaid share. The collector hotkey and the tier schedule are code constants in `reliquary/constants.py` (`PAYOUT_HOTKEY`, `PAYOUT_TIERS`: each tier a fraction and the chain block it takes effect from), with `PAYOUT_COLDKEY`, the coldkey that must own the hotkey: registering a hotkey needs no signature of it, so a hotkey registered first by anyone else gets nothing and its part burns. A tier is a release; every validator holding it switches at the same block (section 3).
- **Payer, burner, receipts**: `reliquary ledger pay | pay-auto | burn-surplus | publish | collector-status | journal-init | settle | withdraw | clear-held | find-nonce` run on one machine.
  - One pass runs at a time: `pay --execute` and `pay-auto` open the journal once, which takes the lock beside it (`journal.sqlite.lock`), and hand that journal to the pass; they hold it for as long as they run, and a second one exits with status 4 having done nothing. Only a lock another process holds is status 4: a lock the system cannot take (`ENOLCK`, say) or a journal that fails to open is an error (status 1), and the lock is released before the error is raised. A dry run takes no lock: it reads a copy. The other commands that write the journal (`settle`, `withdraw`, `clear-held`, `journal-init`, `burn-surplus` with `--execute`, `burn-record`) open it the same way: while a pass holds it they stop on "another payer holds" and write nothing, so run them while no pass is running.
  - There is one journal, `~/.reliquary/payout/journal.sqlite`, and the receipts go to `~/.reliquary/payout/receipts/`.
  - Back up `~/.reliquary/payout/`: the journal is the record of what was paid and burned. Never copy it to run a second payer: a second journal would not know what the first paid. A restored or copied journal stops at its first pass (see "Restoring the journal").
- **Reads**: an archive node (`--network archive`, for blocks days back), and the bucket, read-only, for the registry, the period archives (`reliquary/corpus-periods/`) and the contract orders' closing documents (`reliquary/corpus-closings/`: one `LIST` of the prefix, then a `GET` of each listed closing it needs). A read the key is refused fails the pass: a refusal is never read as "no closing".
- **Writes to the bucket**: only `publish --execute`, under `reliquary/public/payouts/`. Give it credentials that can write that prefix and nothing else, set only for the publish command.
- **Checking the receipts**: `reliquary ledger verify-receipts` runs anywhere, with no credential: it checks the public receipts against themselves and the chain, and fails on an index that does not list them in a list.

## Who signs what

| Key | Signs | When |
|---|---|---|
| The collector's coldkey | the hotkey's registration; the payer's proxy (`Proxy.add_proxy`, `remove_proxy`); a rejection (`Proxy.reject_announcement`); a surplus burn (`burn_alpha`) | at setup, then rarely: it can stay offline, on a hardware wallet |
| The payer's key | the payouts, as a `Transfer` proxy of the collector's coldkey | every day |
| The collector's hotkey | nothing | it only has to be registered |

- A payer is named with `--payer <account>`. It holds one `Transfer` proxy on the collector's coldkey, and no other proxy there: a pass stops otherwise. Without `--payer`, the collector's own wallet signs each batch.
- A payer whose proxy has a delay is named with `--payer-delay <blocks>` as well: it announces each batch, and executes it once the delay has passed. From 10 % of the unpaid share routed to the collector on, a pass sends nothing unless that delay is at least 7,200 blocks (24 h).
- The payer's key can live in a signing service of its own on the signing host instead of a wallet on this machine: `--signing-service` replaces `--wallet-name`, for a payer with a delay only. See [`signer-payouts.md`](signer-payouts.md).
- No proxy of the payer's type can burn: `burn_alpha` is signed by the collector's coldkey only (section 4).
- The journal belongs to the account that signs the payouts (`journal-init --payer`), and follows its nonce.

## 1. The collector's keys

1. Create a new coldkey and a hotkey under it. Write the mnemonic down offline, or keep the coldkey on a hardware wallet.
2. Never use the owner's coldkey or the subnet owner hotkey: the chain treats every hotkey of the subnet owner's coldkey, and the owner hotkey, as the owner's and keeps their incentive. The weight setter refuses such a hotkey and burns its part; `pay` and `burn-surplus` refuse such a collector.
3. Send a little free TAO to the collector's coldkey: it pays the registration, the proxy's deposit and its fees, and keeps the account alive. Send some to the payer too: it pays the fees of every pass and, with a delay, the deposit the chain reserves per announcement and returns when it is executed or removed.
4. Do not set an auto-stake destination on the collector's coldkey: the chain would credit the collector's incentive there, while the payer and the burner read only the collector's position on its own hotkey.
5. With a payer, the collector's coldkey signs `Proxy.add_proxy(delegate: <payer>, proxy_type: Transfer, delay: <blocks>)`. Only change that delay, or give a proxy back to a key, once that key has no announcement left: an announcement outlives the proxy it was made under and is executable again under the next one.
6. Initialise the journal at the signing account's nonce, once, before any execution:
   ```
   reliquary ledger journal-init --collector-coldkey <collector coldkey> --collector-hotkey <collector hotkey> [--payer <payer>] --reason "first journal"
   ```
   It refuses if the bucket's published receipts, or the local ones, list a paid batch this journal does not hold.

## 2. Register the hotkey on the subnet, when tier 1 is ready

1. Prepare the tier-1 release first (section 3): the new UID is immune only for the subnet's immunity period, and earns nothing until tier 1 takes effect.
2. Register the collector's hotkey on netuid 81, signed by the collector's coldkey. It costs the registration burn (check it first). The subnet is full, so registering evicts the weakest UID that is not immune.
3. Check it:
   ```
   reliquary ledger collector-status --collector-hotkey <collector hotkey> --collector-coldkey <collector coldkey>
   ```
   It prints the UID, the coldkey (flagged if it, or the hotkey, is the owner's), whether stake transfers are open, the commit-reveal setting, and the block its immunity ends at.

## 3. Route the unpaid share, tier by tier

A schedule holds any tiers; the one released first is 1 % then 100 %. Validators with a permit must route alike: in an epoch where they disagree, Yuma clips the minority. So a tier takes effect at a chain block carried in the release, not when each validator restarts:

1. **Before**: note MinerBurned, the share of the miners' incentive the owner's hotkeys kept at the last tempo:
   ```
   reliquary ledger collector-status --collector-hotkey <collector hotkey>
   ```
2. **Release**: a pull request adds `(<activation block>, f)` to `PAYOUT_TIERS` in `reliquary/constants.py` and updates the expected schedule its test pins (`EXPECTED_PAYOUT_TIERS`), and nothing else. Choose the activation block at least two tempos (722 blocks) after the merge, so the image is built and every validator holds it first: `python scripts/payout_tier_block.py` prints it from the finalized head, read-only. The tier-1 release also replaces the placeholder hotkey with the registered one, once `PAYOUT_COLDKEY` holds it on the subnet.
3. **Before the activation block**: restart on the release every weight setter that does not update by itself, and check that every validator with a permit runs it. Never advance a tier while one lags.
4. **After the activation block**, from the tempo commit-reveal allows (collector-status prints it):
   ```
   reliquary ledger collector-status --collector-hotkey <collector hotkey> --before <MinerBurned before> --fraction <f> --from-fraction <previous f>
   ```
   Shares are written 0 to 1 (1 % is 0.01). `AS EXPECTED` means the collector's part of the unpaid share is about `f`.
5. **If it did not**: a validator is not running the release (read its weights), or the hotkey has no UID. To roll back, release a tier with a later block and fraction 0. Never roll back to 0 while a collector-rail order is live: its miners are paid only by the collector.

The collector's hotkey and its policy are published in [`docs/collector.md`](../collector.md): what it receives, what it pays, what it burns (only its own stake: `burn_alpha` never reaches the alpha miners hold on its hotkey), what it keeps, and how to check each. Update that page's state with each step: a payer in service, the receipts' public address, a first order on the rail, a burn. A payer added after the 1 % tier gets its proxy with the delay (section 5): from 10 % on, a pass sends nothing without it.

## 4. Burn the surplus

A burn is available while no collector rail has ever run. Two witnesses say so, and either one stops the burn: the canonical registry contains only native rails (read again after the finalized balance), and the public index of receipts lists no transfer the collector paid. An execution that cannot read the index burns nothing. Once a collector rail has started, the command keeps the whole balance: no rule yet bounds everything the collector may still owe, or proves a period closed.

```
reliquary ledger burn-surplus --collector-coldkey <collector coldkey> --collector-hotkey <collector hotkey> --cap <alpha per day>
```

The dry run prints the stake, what is owed, awaiting audit and in flight (an announced batch is in flight until it is paid), the surplus, and the amount the cap leaves.

- **The collector's wallet signs here**, when its coldkey also signs the payouts: `--execute --confirm-rao <amount> --wallet-name <wallet>`. The burn is a batch of the journal, counted against the day's cap, with its own receipt. The cap counts the amount asked of each burn, not the amount the chain then burned: the chain burns at most what is asked, so a day's burns never exceed the cap, and may fall short of it.
- **With a payer**, the coldkey is not in this command: add `--payer <payer>` (and `--payer-delay`, as given to `pay`) so that the payer's journal is read. `--execute` is refused. The collector's coldkey then signs `SubtensorModule.burn_alpha(hotkey, amount, netuid)` of the amount printed, and the burn is entered in the journal from the chain (below): it then has its receipt and counts against its day's cap.
  - Run the dry run again right before each signature, and sign the amount it prints then: the stake and what is owed move every tempo.
  - Never sign the same call twice. Nothing on the chain ties a burn to a plan: a second signature burns the same amount again, out of the reserve and of what is owed.
  - Record it as soon as it is final, before any other burn:
    ```
    reliquary ledger burn-record <extrinsic hash> --block <block> --collector-coldkey <collector coldkey> --collector-hotkey <collector hotkey> --payer <payer> [--execute]
    ```
    Nothing is signed. The extrinsic must be in that finalized block, have succeeded, and show one `AlphaBurned` of the collector's own stake on its hotkey and subnet, and nothing else on the subnet: one that burned and also moved stake is refused. The amount recorded is the one that event shows, under the UTC day of the block, and the receipt names who signed the extrinsic and the call it carried. An extrinsic is entered once. The cap cannot stop a signature made outside this tool: it is the dry run before it that says what the day's cap leaves, counting every burn recorded.

Publish receipts after each execution.

## 5. Pay collector-rail orders at J+2

Before the first collector-rail order:

- every validator with a permit runs the weight setter that gives collector-rail work no weight (`jobs create --payout-rail collector` asks for `--fleet-skips-collector-rail`): otherwise the order is paid twice;
- to put new priced eval and generation orders on the rail by default, set `RELIQUARY_ADMIN_DEFAULT_PAYOUT_RAIL=collector` together with `RELIQUARY_ADMIN_FLEET_SKIPS_COLLECTOR_RAIL=1`. It applies to an order that is not base and names a price ceiling; a retried job keeps its stored rail. With `RELIQUARY_ORDER_PRICING=contract`, only orders on the collector rail are priced by contract; any other order is priced by auction;
- the payer was not rehearsed on a testnet before its first real pass. What stands in for it, on the main chain:
  - a dry run (`pay` without `--execute`) read by a person before the first real pass, and a first order small enough that one day of it is an amount that may be lost;
  - the ceilings at that first day's amount: the signing service's (`MAX_PER_DAY`, `MAX_PER_BATCH`) and, for a pass with no person, its own;
  - the first announcement compared, during its 7,200 blocks and before anything can move, with the day's computation: the transfers the signing service recorded for it (`GET /v1/payout/sign/status`) and the pass's public receipt. The collector's coldkey rejects it if they differ;
  - the first execution read on the chain: the stored extrinsic hash is found there and its events reconcile with the plan.

  A rejection by the collector's coldkey, a removal of the proxy and a withdrawal have then run in tests only: the first of each on the main chain is read by a person before the next pass.

### A day with no delay

1. After 12:00 UTC, a dry run:
   ```
   reliquary ledger pay --collector-coldkey <collector coldkey> --collector-hotkey <collector hotkey> [--payer <payer>]
   ```
   It prints the pass's total in rao and its plan digest, what is due, and what waits (under the floor, unfunded, ownerless) or is held for a person (a rate not frozen, an amount changed since first sent, the subnet owner's coldkey, a coldkey the chain refused three times).
   A contract order's pay is held whole until a valid closing document is read for it, whatever is already due: `contract_closing_missing` (none written by the pass's time yet) or `contract_closing_unreadable` (one that cannot be parsed). A closing absent or unreadable holds that order only. Once a valid one is read, its debts are taken from the order's pay and the rest is paid. `contract_closing_late` lists the retired contract orders among them with no closing yet: an order that ended and never wrote one holds its pay until a person writes it (`reliquary/corpus-closings/<task>.json`, written once). `ledger report` lists the same under `contract_holds`.
2. On the owner's go, the same command with `--execute --confirm-rao <total> --confirm-plan <digest> --wallet-name <wallet of the account that signs>`.
3. Then `reliquary ledger publish --execute`: a pass stops while a paid batch of an earlier one is not in the public index. It reads the chain's finalized head first (`--network`), and holds a receipt whose transfers would let anyone execute an announcement nobody could read in time (see "It executes only what was published in time").

A batch paid this way, without an announcement, is out of the announcement watch's reach. The watch never counts it as paid: it reports it as a receipt the chain does not bear out, and its obligations as owed once late. From 10 % of the unpaid share routed to the collector on, which includes the 100 % tier, `ledger pay` already sends only through the payer's proxy with a delay of at least 7,200 blocks (`DELAYED_FROM_FRACTION`).

### A day with a delay

1. **The pass of D+2, 12:00 UTC, announces.** The dry run, then `--execute --confirm-rao ... --confirm-plan ...`, with `--payer-delay 7200`. This is where the go is given: the amounts and destinations are fixed in the announcement. The receipt lists each batch's `announcement.call_hash`; the payer's entry in `Proxy.Announcements` holds the same hash.
2. **The next day's pass executes.** `--execute` alone, with no confirmation, executes every announced batch that is past its delay and due: its plan was confirmed when it was announced. The same pass then announces what became due, which does need its confirmation.
3. **A pass waits at most `--wait-seconds` (600) for the end of a delay.** An announcement lands a little after its pass began, so the next day's pass, run at the same time, finds it a few blocks short and waits. If it is short by more than that, the batch is left to the next pass: with one pass a day the transfer would land a day late, so schedule a second pass later the same day.
4. Publish the receipts after each pass that sent anything.
5. **A pass announces only while the announcement watch is watching.** An announcement stands a day so that it can be read and refused, and that protects only while somebody looks ([The announcement watch](#the-announcement-watch)). Just before the pass, the command reads the watch's last runs on GitHub's public API, with no token. The pass announces a batch only if the newest complete observation on `main` is less than three hours old on GitHub's own clock (the `Date` of its answers, asked so that no cache answers in GitHub's place), was made by a run created in those three hours, and names the pass's own collector and payer. Two seconds come off the three hours: one because the `Date` is in whole seconds, one for the tolerance between the host's two clocks. Both ages count the time passed since the reading, on the host's boot clock (`CLOCK_BOOTTIME` under Linux, which goes on while the machine is suspended; the monotonic clock elsewhere), and are judged three times for each batch: before it is composed, once it is and before it is reserved, and a last time once it is reserved and its announcement composed, immediately before its signature is asked for. Refused at the first two, the batch is neither reserved nor signed, and its obligations stay due. Refused at the last, no signature is asked for: the batch is released in the journal as `expired` with the reason, its obligations are due again in the same transaction, and the receipt lists it. In each case nothing more is announced in that pass. A signature asked for in time follows its course to the announcement's finality. The wall clock never ages an observation, but it must have gone on as the boot clock did since the reading: if either went back, or the two differ by more than a second (a clock was set, the machine was suspended or restored), nothing more is announced in that pass, and the next one reads GitHub again. The reading reads the two clocks itself, one after the other, just before its first request to GitHub: the second of tolerance is counted from there over the whole pass, whatever the reading waited before it started. A restoration that sets both clocks back together is not seen by that comparison ([Restoring the machine](#restoring-the-machine)). The host's clock is not what ages it, but it must agree with GitHub's: each answer's `Date` is compared with the host's clock as that answer arrives, and a difference of more than five minutes either way announces nothing (the receipt keeps the largest, `clock_skew_seconds`). A run created earlier and run again does not count: it keeps the commit `main` had when it was created. That observation must also allow new announcements: just after `Observed`, the watch writes a step named `New announcements: allowed`, or `New announcements: blocked (...)` when it found a proxy it does not expect, an announcement it does not know or one listed twice, a batch that does not reconcile, receipts that do not agree, or more open than its cap. Blocked, missing (a watch older than this rule) or unreadable, nothing is announced. A debt that is only overdue does not block: the pass announces what settles it. The newest observation decides, whatever an older one said. Otherwise it stops before that announcement (exit 3): what it planned stays due, and a later pass announces it. Removals and executions do not wait on the watch. No option announces without it. A dry run reads it too and says what an execution would refuse; the receipt keeps what was read and how it was judged (`watch`). The machine that runs the pass must reach `api.github.com`.

### A day with no person

`reliquary ledger pay-auto` is the day with a delay, run by a timer. It is `pay --execute` for a payer whose key is in the payout signing service ([`signer-payouts.md`](signer-payouts.md)), at the approved terms, with these differences:

- **No person confirms the plan.** A plan of at most `--max-announce` alpha is announced under that rule, and the receipt says `confirmed_by: rule` with the ceiling. A larger plan stops the pass and announces nothing: a person reads it and confirms it with `pay --execute --confirm-rao ... --confirm-plan ...`, or the ceiling is raised. Set the ceiling close to what a day really pays. It is the owner's figure, like the signing service's day ceiling, and it counts one pass: the service's ceiling is the one that bounds a day.
- **It only announces, then executes what was announced.** The delay is fixed at 7,200 blocks and the key is the signing service's: there is no option for a wallet, for a shorter delay, or for a person's confirmation. What it announces stands on the chain for a day before it can be executed.
- **It publishes.** Before the pass it publishes what an earlier pass wrote and did not publish, and after the pass what this one wrote, also when the pass raised. The bucket credentials for that are its own, `RELIQUARY_PAYOUT_PUBLISH_ACCESS_KEY_ID` and `RELIQUARY_PAYOUT_PUBLISH_SECRET_ACCESS_KEY`: give them read and write access to `reliquary/public/payouts/` and nothing else. The pass itself reads the archives, the closings and the registry with the read-only credentials (`R2_ACCESS_KEY_ID`). `--no-publish` leaves publishing to a `publish --execute` run after each pass.
- **It executes only what was published in time.** Until its receipt is public, an announced batch is only a hash on the chain. The receipt shows its transfers, and whoever reads them can compose the call and execute it once it is past its delay. So the index keeps, beside each announcement (the call's hash and the block it landed in), a proof of when it could be read (`listed_block`): a finalized block its publisher read after the receipt and that line were both read back from the bucket, never the one read before the receipt was written. A pass executes an announced batch only when the index shows its announcement with a proof less than 600 blocks after it landed: what it pays could then be read by anyone for at least 6,600 of the 7,200 blocks it stood. A line is first written with no proof, and the proof by a second write; a proof once written is never replaced. With no proof (the chain could not be read after the write: a later `publish` writes it) or a late one, the announcement is not executed. The index is read where the receipts are published: in `--bucket` when one is named, with the publishing credentials when the pass publishes.
- **Past those 600 blocks, it removes the announcement.** An announcement the index does not show listed in time is never executed. The publisher reads the chain again for each receipt that shows an announced call (in the batches it lists, or among the announcements its pass found standing), just before it writes it, and holds the receipt while the payer still holds an announcement of that call that no index line lists, 600 blocks or more after it landed; it holds it too when the chain cannot be read. A held receipt is not written and not indexed (`held` in `publish`'s output, `held_receipts` in the pass's last line). The pass marks the batch and removes its announcement (`Proxy.remove_announcement`). The batch's obligations stay reserved until that removal is final and moved nothing; then they are due again, and a later pass announces them again. The held receipts are published once that announcement has left the chain. A receipt whose bytes were public in time but whose line was written late (a publisher that died between the two, an index that could not be written) stays public, and its announcement is removed all the same: nothing but the index says when it could be read. Nothing here needs a person. `listed_block` is the publisher's own word: the independent check is the announcement watch, which alerts on an announcement no published receipt names 600 blocks after it was made.
- **A stop does not hold a removal.** A removal pays nothing. A pass that stopped for anything but its journal (a paid batch not yet published, an announcement the journal does not know, the payer's proxy, an announcement gone from the chain) still sends the removals, and nothing else: it executes nothing and announces nothing. So a held receipt that also lists a paid batch does not block its own way out: the pass stops on the unpublished paid batch, removes the late announcement, and the receipt is published after it. A pass that does not know its journal (a batch whose fate is unknown or that waits on a person, a nonce it does not expect, a journal kept for another account) sends nothing at all.
- **It rebuilds the receipt a dead pass did not write.** A pass that stopped between an announcement's inclusion and its receipt leaves a batch announced that no receipt lists. Before anything else, the next pass, while that announcement is less than 600 blocks old, writes a receipt for it from the journal (`payout-<pass day>-announcement-<batch>.json`: the call's hash, the block, the delay, the transfers), publishes it, and reads the index again. With `--no-publish` the rebuilt receipt waits for `publish --execute`. An older announcement gets no receipt: the pass removes it.
- **Its exit status is what an alert reads.** `0`: nothing to look at. `3`: the pass stopped, and a person reads its receipt. `4`: another pass was running, and this one did nothing. `1`: an error. Its last line of output is `pay-auto ` followed by one JSON object: the pass day, why it stopped if it did, who confirmed the plan, what was planned and paid, the batches by state, the batches another account executed, how many receipts were published, the receipts still held after the pass, the announcement receipts rebuilt from the journal, and the receipt's path.

```
reliquary ledger pay-auto --collector-coldkey <collector coldkey> --collector-hotkey <collector hotkey> --payer <payer> --max-announce <alpha>
```

On the machine that runs it:

1. A system user of its own, which owns `~/.reliquary/payout/` and nothing else. Nobody else writes the journal.
2. An environment file readable by that user alone, with the signing service's client variables (`RELIQUARY_PAYOUT_SIGNER_URL`, `_CA`, `_CERT`, `_KEY`), the bucket's read-only credentials, and the two publishing variables above.
3. The timer and its unit: [`docker/reliquary-payout.timer`](../../docker/reliquary-payout.timer) and [`docker/reliquary-payout.service`](../../docker/reliquary-payout.service). Two passes a day, at 12:10 and 13:40 UTC: an announcement lands a little after its pass began, so the next day's first pass waits a few blocks for it, and the second pass executes what the first one left. The second pass runs 450 blocks after the first: an announcement the first pass left with no published receipt is still young enough for the second to publish one in time. The timer is persistent: a pass missed while the machine was down runs when it is back.
4. An alert on the unit's failure (`OnFailure=`): statuses 3 and 1 fail the unit, 4 does not.

A stop is not always a person's work: a batch sent earlier that may still land stops a pass, and the next one goes on. What does wait on a person is listed in "When a command stops".

### Stopping a batch before it is paid

- `reliquary ledger withdraw <batch> --reason ...`: the next pass that executes removes the announcement (`Proxy.remove_announcement`, signed by the payer); the batch's obligations are due again once that landed, and are announced anew.
- The collector's coldkey can reject an announcement itself (`Proxy.reject_announcement`). The pass then finds it gone, reads the block it left the chain in, and stops, naming the rejection: a rejection is a person's no, and the batch's obligations are not announced again by themselves. Once the cause is understood: `reliquary ledger settle <batch> --not-landed --evidence ...`.

### A batch another account executed

Once its delay has passed, an announcement can be executed by any account (`Proxy.proxy_announced`): the call is the announced one, so the transfers are the planned ones, and the other account pays the fee. A pass that finds an announcement gone, though its journal neither executed nor removed it, looks for the block it left the chain in (an archive node), and in it for the extrinsic that carried the announced bytes:

- **One plain execution of it, and nothing else** (an extrinsic whose outermost call is `Proxy.proxy_announced`, whose decoded call names the payer as its delegate and the collector's coldkey as its real account, ending with the announced call, with one `ProxyExecuted` event): the batch is settled as its own execution would be. `Ok`: paid, under that extrinsic's hash, which the receipt and the public index then list; its events are reconciled with the plan like any batch's. `Err` with no stake moved: the announcement is consumed, the batch's obligations are due again and the attempt counts. The same bytes executed for another delegate or another account are another announcement's, and settle nothing.
- **Anything else** (a rejection, a removal with the payer's key outside the journal, an execution wrapped in another call, nothing found, a block that cannot be read): the batch waits on a person, and the pass says what it found. So does an execution with a rejection or a removal naming the same call in the same block, whether that one took effect or not, or with any other extrinsic holding the call that did not fail outright: the block alone does not say what took the announcement off the chain, and the obligations stay reserved.

The receipt lists such a batch under `recovered`, with `executed_by`.

### The defaults are the approved ones

- obligations due J+2 at 12:00 UTC, in alpha at each order's frozen rate, from the rail's first work period; with a delay, fixed and announced then, and landed at the pass of J+3;
- paid to the coldkey that owned the hotkey at the end of the work period;
- the floor per destination: the chain's minimum stake, 0.002 TAO (`DefaultMinStake`), in alpha at the subnet's price at the pass, raised by 25 %. `--min-transfer` may replace it, but no floor goes below the chain's transfer minimum, 0.0001 TAO (`DefaultMinTransfer`), at the same price and margin;
- batches of at most 16 transfers, never more than 28. Each batch is also cut to 90 % of what one extrinsic may weigh: under `Proxy.proxy_announced`, 16 transfers declare about 56 % of that limit at runtime spec 497 and 28 about 99 %, so a batch is cut at 25;
- reserve 0.

## When a command stops (exit code 3)

It says why, and sends nothing:

- **A batch or burn sent earlier may still land.** Wait, and run again later.
- **The node refused a batch or burn into its pool** (for example, no TAO left for fees). It was never sent: its obligations are due again at once, and no attempt is counted. An announced batch's execution refused this way leaves the batch announced: every pass tries it again first and stops before announcing anything new, until the cause is fixed or the batch is withdrawn.
- **The chain refused an execution** (the proxy was removed, the announcement no longer fits): the batch is marked to be withdrawn, and the next pass removes its announcement.
- **The chain could not be read.** Run again; nothing was settled on the bad read.
- **The signing account's nonce is not the one the journal expects.** Its key signed something the journal did not (or the journal is not the one that paid). Find what took the nonce, read-only:
  ```
  reliquary ledger find-nonce --collector-coldkey <collector coldkey> [--payer <payer>] --nonce <nonce> --from-block <block> --to-block <block>
  ```
  Once every such extrinsic is accounted for, re-align: `reliquary ledger journal-init ... --resync --reason "<what was checked>"`.
- **A batch waits on a person** (its nonce went to another extrinsic, its outcome is unreadable, it landed not as planned, or its announcement is gone from the chain, though the journal neither executed nor removed it, and not by another account's plain execution). Read its block on chain, then decide, with no default:
  ```
  reliquary ledger settle <batch id> --landed --evidence "<extrinsic, block, events>"
  reliquary ledger settle <batch id> --not-landed --evidence "<extrinsic, block, events>"
  ```
  `--landed` marks its obligations paid (or its burn counted); `--not-landed` makes them due again. A batch that landed not as planned can only be settled `--landed`. An announced batch is settled `--not-landed` only once a pass has read its announcement gone; one stopped at its announcement cannot be settled `--landed`: withdraw it.
- **An announced batch is not listed in time in the published index.** Within 600 blocks of its announcement, publish the receipt that lists it (`reliquary ledger publish --execute`; an execution rebuilds one from the journal when no pass wrote it): the pass executes the batch once it is past its delay. Past 600 blocks there is nothing to do by hand: the next executed pass that reads the index removes its announcement, `publish` holds the receipts that show its transfers until it has left the chain, and its obligations are announced again once the removal is final. A pass stops on such a batch only when it is past its delay and the index could not be read.
- **Nothing more is announced: the announcement watch is not watching.** No run of the watch created on `main` in the last three hours made a complete observation (running an older run again does not count), its newest one names another collector or payer, its runs could not be read on GitHub, an answer carried no `Date` or came from a cache, GitHub's clock and the host's differed by more than five minutes when an answer arrived (check the host's clock), the host's boot clock went back or its wall clock went on differently by more than a second since the reading (a clock was set, the machine was suspended or restored: the next pass reads GitHub again), or the watch's newest observation blocks new announcements or says nothing of them (read its report in the watch's issue and resolve what it found: the stop names the classes). What the pass removed or executed before stands, and what it planned stays due. A batch that was reserved when its proof expired is listed `expired`, never signed: no signature was asked for, and its obligations are due again. Read the last runs of `payout-watch.yml` and its repository variables (`PAYOUT_WATCH_PAYER` is the payer the pass names), run it by hand (`gh workflow run payout-watch.yml`), then run the pass again. GitHub answers sixty requests an hour to an address that sends no token: a refusal for that reason ends within the hour.
- **An announcement the journal does not know** stands on the collector's coldkey under the payer's name: the payer's key was used outside the journal, or the announcement outlived a proxy. Nothing is sent while one is left. The collector's coldkey rejects it.
- **A coldkey held after three refused transfers.** Once that is fixed: `reliquary ledger clear-held --coldkey <coldkey> --evidence "<why it can be paid now>"`.
- **An unattended pass's plan is above its ceiling** (`pay-auto --max-announce`). Nothing was announced. A person runs the dry run, reads the plan, and confirms it with `pay --execute --confirm-rao ... --confirm-plan ... --signing-service`; or the ceiling is raised, on the owner's word.

Status 4 is not a stop: another pass held the journal, and the command did nothing.

Never sign anything else with the account that signs the payouts: every pass stops until the journal is re-aligned.

## Restoring the journal

A journal restored from a backup does not know the batches sent since: the next pass stops on the nonce. Before re-aligning it:

1. Publish any local receipts not yet published.
2. Compare the published index with the restored journal: `journal-init --resync` refuses while a published or local receipt lists a paid batch the journal does not hold.
3. Account for every extrinsic of the signing account since the journal's last batch with `find-nonce`.

A journal lost with no backup is not replaced by a new one: `journal-init` refuses while receipts list paid batches it does not hold.

## Restoring the machine

A machine restored from a snapshot, or resumed from a saved state, can bring back a pass that was running, with the watch's observation it had read. The pass compares its two clocks, and a restoration that moves one of them stops its announcements. One that sets both clocks back together can escape that comparison. So after a restoration that is known:

1. Stop every pass that came back running (`pay-auto` and its timer, a `pay --execute` in a terminal). Do not let it go on.
2. Reconcile what was in flight with the chain: a dry run (`reliquary ledger pay`) names the batches the journal holds as sent or unknown, and `find-nonce` accounts for each extrinsic of the signing account the journal does not hold. If the journal itself was restored, see "Restoring the journal".
3. Run a new pass. It reads GitHub again, and judges the watch's observation on clocks read after the restoration.

The same holds on a host with no `CLOCK_BOOTTIME` (macOS, Windows), where the monotonic clock is compared with the wall clock in its place.

## The announcement watch

Every payout of a payer with a delay stands on the chain for at least 7,200 blocks, as a hash in `Proxy.Announcements`, before anyone can execute it. The watch (`reliquary/ledger/watch.py`) looks at it from outside the payer's host and the control host, every hour, with no credential, and says when what is announced is not what was published. It runs from the day it is merged, before there is a payer.

```bash
python -m reliquary.ledger.watch --collector-coldkey <collector coldkey> --collector-hotkey <collector hotkey> \
    [--payer <payer> --base-url <public receipts address> --max-open <alpha>] [--json]
```

It reads, at the finalized head of a public node, the collector's proxies; with a payer, also the payer's announcements, and the public receipts and their index. It recomposes each published batch's call from its transfers, with the node's metadata, as the ledger composes it. Each read stands alone: when the payer's announcements or the receipts cannot be read, the collector's proxies are still checked, and an announcement for another account stays an alert. Exit 0 when nothing is wrong; 1 on an alert, whatever else could not be read; 2 when nothing read is wrong but something could not be read: a watch that cannot see says so; 64 when it is not configured to run.

**With no payer** (no `--payer`), any proxy of the collector's coldkey is an alert, the payer's own included: nothing should hold one yet. **With a payer**, `--base-url` and `--max-open` are required: without the receipts there is nothing to check an announcement against, and without the ceiling a published announcement of any amount raises no alert. `--max-open` is the payer service's `MAX_OPEN` (twice its `MAX_PER_DAY` by default).

An alert is:

- an announcement no receipt names, 600 blocks (about two hours) after it was made: time for the pass to publish its receipt, and about 6,600 blocks still left to say no;
- an announcement whose published transfers do not compose to its hash: what would be executed is not what was published;
- an announcement for another account than the collector's coldkey;
- one call announced more than once, from the block the second copy lands: an execution removes every copy whose delay has passed, so copies listed in different blocks can be paid once per block, up to as many times as there are blocks. `Proxy.reject_announcement` with its hash removes every copy, the intended one included;
- an announcement still standing 1,800 blocks after its delay: the day's passes did not execute it, and any account may;
- more alpha announced and open at once than `--max-open`;
- any proxy of the collector's coldkey other than the payer's one `Transfer` proxy with at least 7,200 blocks of delay, and with no payer configured, any proxy at all;
- a receipt that does not add up (`reliquary.ledger.verify`, without the chain);
- with a payer, a published batch whose transfers are not what the J+2 rules owe, against a plan the watch recomputes itself (below);
- with a payer, what is owed and in no batch six hours after it was due: an alert of its own, not a reason to reject anything.

**The plan it recomputes** (`reliquary/ledger/plan_check.py`). With a payer, the watch reads the period archives, the contract orders' closing documents (closed by its head's time, as the archives are written by it) and the task registry itself, with a bucket key that can only read them, and builds the obligations with the ledger's own code (`build_ledger`, at the frozen rate only, as the pass does). At an archive node (`--archive-network`), it reads each hotkey's owner at the end of its work period. From the receipts it takes only each batch's transfers, never what the payer wrote of its plan (`planned_transfers`, `plan_digest`). A transfer conforms when each obligation it names:

1. is listed by the recomputed ledger, at its net amount after any offset of a contract order's debt;
2. is on the collector rail from the rail's first period, its archive marked no other rail, and, for a contract order, its closing read and valid (the pass holds the order's pay until then, by the same rule: `obligations.contract_holds`);
3. is valued at its frozen rate;
4. was due when the batch was announced, at the time of the announcement's block read on the archive node (the approved terms announce nothing ahead of its due time);
5. is owed to that coldkey (its hotkey's owner at the end of the period).

The transfer itself must also:

6. pay their sum to the rao;
7. go neither to the subnet owner's coldkey nor to the collector's;
8. pay each obligation once: in no other transfer, no other standing batch, no batch the chain shows paid;
9. name at least one obligation and a positive amount.

Anything else is an alert naming the transfer, the obligation, both values, and the block before which to reject: the announcement's block plus the payer proxy's delay read on the chain, never the delay a receipt publishes. A receipt that says a batch is paid is the payer's word. The watch counts its obligations as paid only once the chain bears it out and the plan bears out what it says it paid. The chain must show the extrinsic in the block the receipt names, finalized, successful, and the execution of that batch's announcement. That is `Proxy.proxy_announced` with the payer as delegate and the collector's coldkey as real account, its inner call the batch's `Utility.batch_all`, one `transfer_stake` per transfer in order, recomposed from the receipt's coldkeys and alpha amounts and compared to the rao. The extrinsic's signer is not checked: once the delay has passed, any account may execute an announcement. Its `ProxyExecuted` must read `Ok`, with one `StakeTransferred` from the collector to each transfer's coldkey. The hash of that call, recomposed from the receipt's transfers with the metadata of the runtime that executed its block, must be the `announcement.call_hash` the receipt published: a runtime upgrade that changes how calls encode never turns a past payment unpaid. The announcement the execution consumed is found on the chain: among the payer's announcements standing at the end of the block before, one of the collector's coldkey and of that hash, standing for at least the payer proxy's delay, gone at the end of the execution's block, in the block the receipt names. A batch with no announcement is never counted paid. Then each obligation the receipt names must pass the same rules as a standing batch's, against the recomputed plan: known to the plan, on the collector rail, due at the time of the consumed announcement's block, owed to the transfer's coldkey (its hotkey's owner at the end of its work period), and each transfer the exact sum of its obligations, to the rao. An announcement made before its obligations were due stays an alert after its execution, at every pass. A receipt that names another obligation beside a real transfer settles nothing. One extrinsic settles one batch: the same batch published again, identical, counts once, while two different batches that claim one extrinsic are both alerts and settle nothing. Any other difference is an alert too, whatever the receipt's state says, and those obligations are owed. An obligation that two executions the chain bears out both paid is an alert. A burn pays no obligation and is not read. A standing announcement whose receipt says paid is checked like any other. An invalid or unvalued archive of a collector-rail task, from its first period on the rail, makes the plan CANNOT READ: its debt would otherwise leave the late check without a word. Each pass reads, for each paid batch, about nine things from the archive node: the execution's block twice (its events, then its call), its hash, with which the SDK reads the runtime of the block before's state, the collector's proxies, the payer's account and announcements at the block before and at the execution's block, and the announcement's block time. Past about 500 paid batches, the watch needs a cursor. Something owed and in no batch, six hours after it was due, is an alert too, and does not mean anything should be rejected. What the pass holds for a person (a hotkey with no owner then, the subnet owner's coldkey), or what waits under the floor, is a note. A plan that cannot be recomputed (bucket, registry, archive node) reports "CANNOT READ" and checks nothing; that run does not count as an observation.

The archives and the registry say the conditions as they are now. An archive settled again, or a ceiling changed after an announcement, shows as a difference, which is what should happen. Once the registry refuses to change the price, price mode, rate or fixing date of a collector-rail order (#665), the registry as it is now holds the terms the work was done under. A direct write of the registry, made before both the pass and the watch read it, gives both the same value and no difference: the reconciliation keeps no history of the terms.

**Where it runs.** `.github/workflows/payout-watch.yml`, hourly at minute 24, on GitHub's runners, only in this repository (not in a fork). With no payer it needs no secret: a public node, the public receipts, and the workflow's own token to write issues. With a payer it also needs a bucket key that can only read (below), as repository secrets; an error from the bucket is published without the storage account, its endpoint or any URL. The collector's addresses are the pinned constants. Its actions are pinned by commit, and its dependencies by hash (`scripts/payout_watch_requirements.txt`, installed with `--require-hashes --no-deps --only-binary :all:`); it runs from the checkout with no build step: what reports "clear" is what was reviewed. A new `bittensor` in `pyproject.toml` needs that file regenerated (the command is in its header; a unit test checks the two agree).

With no repository variable set it runs with no payer. Once the payer exists, its settings are set one at a time, the payer last, in this order (Settings > Secrets and variables > Actions):

1. the receipts' index is published (`publish --execute`), and read once with no credential at its public address;
2. the variable `PAYOUT_WATCH_RECEIPTS_URL`, that address;
3. the variable `PAYOUT_WATCH_MAX_OPEN`, the payer service's confirmed `MAX_OPEN`, in alpha;
4. the secrets `PAYOUT_WATCH_R2_ACCOUNT_ID`, `PAYOUT_WATCH_R2_ACCESS_KEY_ID` and `PAYOUT_WATCH_R2_SECRET_ACCESS_KEY`: a bucket key that can only `GET` and `LIST` `reliquary/corpus-periods/` and `reliquary/corpus-closings/`, and `GET` `reliquary/tasks/registry.json`, distinct from the pass's own key. Without read access to the closings, the plan cannot be recomputed. `scripts/r2_closings_probe.py`, run with a key's variables, checks that it lists and reads the closings, tells a missing closing from a refused one, and is refused outside them;
5. last, the variable `PAYOUT_WATCH_PAYER`, once the payer's key holds TAO (an account that does not exist cannot be read). Then the watch is run once by hand on `main` (`gh workflow run payout-watch.yml`): its `Observed` step names the payer;
6. then the silence check outside GitHub (`payout-watch-silence` in the platform repository) gets the same `PAYER`.

Without a payer, settings 2 to 4 are not read. Until step 5, a payer's proxy already on chain is an alert, as any proxy is with no payer, and the issue stays open. The payer set without its receipts or its ceiling is refused: "MISCONFIGURED". Without the bucket key, the plan cannot be recomputed: "CANNOT READ", which is no observation, so the pass announces nothing new.

**Where the alert goes.** One open issue labelled `payout-watch` (`scripts/payout_watch_report.py`): opened at the first alert, commented when what it says changes, and once with "Clear" when nothing is wrong again; a person closes it. While something is wrong every run fails, and GitHub notifies as for any failed run. Who receives it is GitHub's notification settings: the repository's watchers, and for a scheduled run the account that last changed its schedule. The subnet owner decides who must watch; a chat webhook would need a secret, and is not set up.

**Saying no** is not the watch's: until the delay has passed, the collector's coldkey signs `Proxy.reject_announcement(payer, call_hash)`, or removes the payer's proxy (`Proxy.remove_proxy`). Both are a person's gesture with the collector's key.

**What it leaves the pass free to announce.** Beside its `Observed` step, a run that observed completely has a second step, named by the report: `New announcements: allowed`, or `New announcements: blocked (<classes>)` with the classes of what blocks the payout pass from announcing new batches, sorted, each once (`scripts/payout_watch_report.py`, `verdict_name`; `reliquary/ledger/watch.py`, `BLOCKING_CLASSES`):

- `unexpected proxy`: any proxy of the collector's coldkey but the payer's one `Transfer` proxy with its delay, or any proxy at all before the payer is set;
- `duplicate announcement`: one call announced more than once;
- `unknown announcement`: an announcement for another account, one no receipt names once the grace is over, or one the receipts place at another block;
- `reconciliation`: a standing batch whose transfers the recomputed plan does not bear out, whose transfers cannot be read or do not compose to its announced hash, and any paid batch the chain or the plan does not bear out;
- `open cap`: more alpha announced and open at once than `PAYOUT_WATCH_MAX_OPEN`;
- `receipts`: receipts that disagree with themselves or with their index, or two receipts of one announcement (its call and its block) that publish different transfers or obligations for it, whether the announcement still stands, was withdrawn or was executed: every entry of every published receipt (its batches and the announcements its pass found standing, `announced`) is compared at every pass, before any is merged by batch id. Published again the same, or with a later state, a receipt is one claim; one call announced in two blocks is two announcements. Two different claims on one are each reconciled while it stands, and none of the obligations they name counts as covered or paid, even once the announcement is executed: they stay owed until a receipt is corrected. Each receipt's form is checked first, before anything merges, filters or reads it (the plan, the comparison, the receipts' own check): a receipt is an object, with a payout receipt's schema and its `paid` totals (and its `burned` ones, if any) objects whose amounts and counts are whole numbers; its index line names its key, gives its totals as whole numbers and lists its paid extrinsics as a list of hashes and its announcements (on a line written since the index lists them) as a list of call hashes with the block each landed in, each announcement (its call, whatever the case of its hash, and its block) once and with no proof or one read at its block or after it: a pass writes nothing else, and two copies with their own proofs would let a reader keep the one it likes (the pass's own reading applies the same rule, `announcements_problem`, and also skips every line of a key the index lists more than once: such a line proves none of its announcements listed in time, and another receipt's line, its key listed once, still proves its own; that reading never stops on an index, whatever it holds); and its time (`as_of`), if any, is a finite number a publication can sort the index by; a receipt, or an index line, that is not is a receipt problem said with its key, and the receipt is taken out whole: it covers and settles nothing, and the others are read and verified. The index lists its receipts in a list (an empty one lists none): an index whose `receipts` is absent, null or anything else is a receipt problem, and no receipt is read, so none covers or settles anything. A key the index lists more than once, even on identical lines, is a receipt problem said once: every line of it and its receipt are taken out, and none of its lines is chosen. The index carries the publisher's schema, unless it lists nothing and has none (what the bucket reads as before its first index): any other schema is a receipt problem, and no receipt is read. Each of its four sections (`unreported`, `recovered`, `batches`, `announced`) is a list of objects, each naming its batch (a text) and, but in `announced` (whose entries carry a status), a state a pass writes; transfers are a list of objects, each with a coldkey, a positive whole amount and a list of obligation ids; an announcement an entry claims (any in `announced`) has a call hash of 0x and 64 hexadecimal digits and, once the entry says it landed (its state, the block it left the chain, the block it is executable from, a landed announcing extrinsic, or a place among the announcements found standing), a block from 1 to the finalized head. Each entry that is not is a receipt problem, taken out of the comparison, the coverage and what is paid, and the report goes on with the rest. An attempt whose announcement did not land names no block: it is not compared, and covers nothing. A debt is covered only by a claim of a standing announcement placed in its block on the chain, not contested, that bore out every check.

A debt late alone, and a batch every check bore out that is only late in its execution, are alerts that do not block: the pass may announce what settles them. The run stays red for any alert; what the pass reads is this step, never the run's conclusion. A run with no complete observation has neither step, and a result whose alerts the watch did not classify gets no verdict step: either way, the pass announces nothing.

A blocking alert stays until what it names is reconciled: it is not cleared by time. Not built yet: a traceable correction of a wrong receipt, and, for a gap that cannot be undone, a resumption aimed at the one batch concerned after its funds and obligations are checked; the alert stays visible either way.

**What it does not cover.**

- It recomputes the plan with the ledger's own code: an error in that code, which the pass shares, gets through, and only a recomputation by other code would catch it. That the archives say what the work was is for the settler and the audits.
- It reads one node. A node that hides an announcement hides it from the watch.
- It runs when GitHub runs it. A schedule can be late by minutes, sometimes more; the delay leaves about 23 runs before an announcement can be executed. A second workflow, `.github/workflows/payout-watch-heartbeat.yml` (`scripts/payout_watch_heartbeat.py`), reports in the same issue when no run of the watch has made a complete observation and written its report for three hours, or for three finished runs in a row: the watch disabled by hand or stopped by GitHub, a stuck run, or runs that do not observe completely (a failed checkout or install, a crash, a run out of time, a read left incomplete, a report not written). It counts a run by its `Observed` step, timed when that step ends, which runs only once the watch has read the chain's head and all the rest and the issue says what it must; a run red with an anomaly found counts, a run that read only part of what it had to does not. Only runs on `main` started by the schedule or by hand count: a run started by hand from another branch runs other code, and so does a pull request's run, which runs the pull request's own copy of the workflow (a fork's branch may be called `main`); neither is an observation or a miss. It lists the runs of each of those two events on its own, so twenty runs of other events never push an observation out of what it reads, and a list it cannot read is said as such, never taken for no run. Runs are ordered by when their last attempt ended, so an old run re-run now is placed now; but an observation counts only when its run was created and its `Observed` step ended both within the three hours. A re-run keeps its run's creation time and commit: re-running an old run runs old code, renews nothing, and is no miss either, observed or not. An `Observed` step with no readable end time (none, one that cannot be read, or one without its zone) does not count: in a run created within the three hours it is a miss, in one created before them it is neutral. The step is named `Observed: collector <SS58> payer <SS58 or none> block <finalized head>`: with the run's branch and the step's end time, read from the run's jobs with no secret, it is what a guard in the payout pass can require before any new announcement (a complete observation on `main`, its run created and its step ended less than three hours ago, of the collector and payer it is configured with). A crash of the watch itself is reported as "CANNOT READ", not as an alert. Run the watch once by hand right after the merge, or the heartbeat's first look may find no run yet.
- Out of its reach: GitHub Actions not running at all, where both workflows are silent; and the repository's issues that cannot be written (issues turned off, the token without `issues: write`), where both runs only fail, red, with no issue. The payout pass does not announce through such a silence: before each new announcement it requires a complete observation on `main`, its run created and its step ended less than three hours ago, of its own collector and payer, read from GitHub's public API with no token (`reliquary/ledger/watch_proof.py`; "A day with a delay"). No watch, or GitHub not answering, means no new announcement; removals and executions go on.
- It does not watch the collector's coldkey itself: a transfer or a burn signed with it directly, or a change of its proxies between two runs that is undone before the next.
- It does not watch the payer's TAO, nor the signing service's ceilings.
- It lives in this repository: whoever can change the payer's code can change the watch.
