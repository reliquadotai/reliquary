# The payer's key in a signing service

The payer of collector payouts ([`collector-payouts.md`](collector-payouts.md))
is an account that holds a `Transfer` proxy with a delay on the collector's
coldkey. Its key can live in a signing service on the signing host instead of
a wallet on the machine that runs `reliquary ledger pay`. That machine then
holds a client certificate of the service and no key that moves stake.

The service is a process of its own (`python -m reliquary.signer.payout_server`,
[`docker-compose.payout-signer.yml`](../../docker/docker-compose.payout-signer.yml)).
It runs from the signer's image and shares nothing else with the signer that
holds the validator hotkey: not the key folder, the journal, the system user,
the port or the client CA. Releasing or restarting one does not touch the
other.

The mode is `disabled` unless the service's environment says otherwise, and
the ceilings are zero unless set. **A change of mode or of ceiling is the
owner's decision**: it is applied on the host from the owner's own words, with
the figure, and read back afterwards.

## What it does and what it cannot do

- **It signs, it sends nothing.** `reliquary ledger pay` asks for one
  signature per batch over mTLS (`POST /v1/payout/sign`), rebuilds the
  extrinsic from its own composition of the call and that signature, and sends
  it. If the rebuilt extrinsic is not the one the service signed, nothing is
  sent.
- **Three calls only.** `Proxy.announce` of a batch's hash,
  `Proxy.proxy_announced` of a batch whose announcement it signed, and
  `Proxy.remove_announcement`. It never signs `Proxy.proxy`: no stake leaves
  without the delay.
- **No request carries call bytes.** A request carries destinations and
  amounts. The service composes the batch itself, a `batch_all` of
  `transfer_stake` from the configured collector hotkey on the configured
  subnet, and refuses when its hash is not the one the client computed.
- **One collector.** The subnet, the collector's coldkey and its hotkey are
  fixed in the environment. The collector's own accounts and the payer are
  refused as destinations.
- **Only under the delay.** Before an announcement or an execution it reads
  the collector's proxies at its finalized head. The payer must hold one proxy
  there and no other, of type `Transfer`, with at least `MIN_DELAY_BLOCKS` of
  delay. A removal needs no proxy. What the collector's coldkey delegates to
  other accounts is its own business: the service does not look at it.
- **One announcement of a call at a time.** It does not announce a call the
  chain already lists for the payer, nor one whose earlier announcement may
  still be included, withdrawn since or not: a removal signed may never be
  sent. Past that announcement's era, with nothing on the chain, the earlier
  one never landed or is gone: it is closed and the call may be announced
  again.
- **The same request again.** A request the service already signed is
  answered with the signature it gave then: the same call, nonce and era,
  never a new signature. Before it gives an announcement or an execution
  again, the service reads its journal and the chain at its finalized head
  as it does for a new request. It refuses once the removal of the batch is
  signed (an announcement closed since is refused too), while the payer's
  proxy is not as required, while the chain lists the call more than once,
  and once the signature's era is over. An announcement the chain already
  lists is answered with `announced` set: it stands, the payer does not send
  it again and reads its fate from the chain. A removal is given again as it
  is, also after the collector's coldkey took the proxy back.
- **Bounded amounts.** A batch is at most `MAX_PER_BATCH`. The batches
  announced within a day of blocks (7,200) total at most `MAX_PER_DAY`. A
  batch counts from the moment it is recorded, before its announcement is
  signed, for 7,200 blocks, withdrawn or not: a removal signed may never be
  sent, and any account may execute a matured announcement. A batch closed
  because the chain no longer lists it stops counting; with a delay of at
  least 7,200 blocks it cannot have been executed inside its day. Both ceilings also
  bound executions: lowering one below a batch already announced stops that
  batch, which can still be removed.
- **Bounded standing announcements.** What may still be executed is at most
  `MAX_OPEN` (twice `MAX_PER_DAY` unless set): the batches of this journal the
  chain still lists for the payer, of whatever day, and those whose
  announcement may still be included. The day's ceiling bounds what is
  announced in a day; without this one, days of announcements left unexecuted
  would add up, and any account could execute them together. Room comes back
  when a batch is executed, removed or rejected and the chain lists it no
  more.
- **Nothing beside an unknown announcement.** Only the payer's key puts an
  announcement on the payer's list. While the chain lists one this journal
  does not know (for another account, or of a call no row names), the key
  signed somewhere else or another journal exists: the service announces
  nothing, and says so in its state. It still executes and removes what it
  announced.
- **A call listed twice is not executed.** The service announces a call once
  at a time, so a call the chain lists more than once was also announced
  somewhere else. An execution removes only the announcements past their
  delay: executed now, the batch would stay announced and be executable a
  second time, by any account. The service refuses the execution and
  announces nothing; the removal of the batch takes every copy.
- **Never executed once withdrawn.** The removal of a batch is recorded before
  it is signed. From then on the service gives no execution of that batch.
- **Mortal signatures.** The era starts at a block the service has seen
  final, give or take five blocks, and lasts at most 256 blocks.

## What a compromised client can do

The service cannot check that the destinations are the miners the ledger owes.
That stays the computation of `reliquary ledger pay`, on the machine that
holds the client certificate.

**Whoever controls that machine, or its certificate, can announce up to the
day's ceiling to accounts of its choice, every day, and have up to `MAX_OPEN`
standing at once.** Unlike the signer's gamma payments, a request does start a
payment here. Four things bound it:

1. The ceilings, held by the service and not by the client. Set the day's
   close to what a day really pays, and leave `MAX_OPEN` at twice that: the
   batch of yesterday waiting for its delay, and the one of today.
2. The delay. An announcement stands on the chain for 7,200 blocks before it
   can be executed. During that time the collector's coldkey can reject it
   (`Proxy.reject_announcement`) or take the proxy back.
3. The record. The service keeps every announcement with its transfers, the
   client's name for the batch and the digest of its plan, and shows them
   (`GET /v1/payout/sign/status`). The chain shows an announcement's hash
   alone: these are the transfers the hash stands for.
4. A reader that recomputes the day from the public archives on a third
   machine and compares it with that record and with the chain. **It is not
   part of this change, and belongs before the collector's share goes above
   its first tier.** Until it exists, nobody is told when an announcement is
   wrong.

Who may call the service is decided by its client CA alone: a certificate that
CA signed is let in, and the service does not tell callers apart beyond that.
So that CA signs one certificate, the one of the machine that runs the passes.
A certificate of the validator signer's CA does not connect here, and one of
this CA does not connect to the validator's signer.

## Before turning it on

1. **Install the service disabled**, with its own folders, system user
   (`10002`), certificates and client CA. Disabled, it needs no key: it
   answers its state and signs nothing.
2. **Create the payer's key on the signing host**, in the service's wallet
   folder mounted writable for this one command:

   ```bash
   docker run --rm --user 10002:10002 --network none --env-file <the service's env file> --volume <the service's wallet folder>:/var/lib/reliquary-payout-signer/wallets --entrypoint python <the signer image> -m reliquary.signer.payout_keygen
   ```

   It prints the key's address and nothing else. The key file is readable by
   its owner alone and never leaves the host: no seed or phrase is shown, and
   there is no backup. A lost key is replaced by a new one and two signatures
   of the collector's coldkey (`Proxy.remove_proxy`, `Proxy.add_proxy`). Keep
   the wallet folder out of the host's backups and snapshots. Run again, the
   command prints the same address and replaces nothing.
3. **Fund it** with a little free TAO: it pays the fee of each extrinsic and
   the deposit the chain reserves per announcement.
4. **Give it its proxy** with the collector's coldkey:
   `Proxy.add_proxy(delegate: <payer>, proxy_type: Transfer, delay: 7200)`.
5. **Initialise the payer's journal** on the machine that runs the passes
   (`reliquary ledger journal-init --payer <payer>`), as for any payer.
6. **Set the limits and switch to `live`**, on the owner's word, then restart
   the service. It stops at start if the key file is not the configured payer.

## Settings

All names start with `RELIQUARY_PAYOUT_SIGNER_`. Amounts are decimal alpha with
at most nine decimals. A malformed value stops the service at start.

| Name | Meaning | Default |
| --- | --- | --- |
| `MODE` | `disabled` or `live` | `disabled` |
| `HOST`, `PORT` | Where it listens | required, `8445` |
| `TLS_CERT`, `TLS_KEY` | Its server certificate | required |
| `CLIENT_CA` | The CA whose client certificates are let in | required |
| `JOURNAL` | Its SQLite journal, on a durable volume | required when live |
| `NETUID` | Subnet of the collector | required when live |
| `COLLECTOR_COLDKEY` | The coldkey whose stake is paid out, ss58 | required when live |
| `COLLECTOR_HOTKEY` | The hotkey that stake sits on, ss58 | required when live |
| `PAYER` | The payer's address, ss58 | required when live |
| `KEY_NAME` | Name of the payer's key file (`BT_WALLET_PATH`/`BT_WALLET_NAME`/`hotkeys/`) | required when live |
| `MAX_PER_DAY` | Ceiling of the batches announced over a day of blocks | `0`: no transfer is signed |
| `MAX_PER_BATCH` | Ceiling of one batch | `MAX_PER_DAY` |
| `MAX_OPEN` | Ceiling of what stands announced at once, of whatever day; at least `MAX_PER_DAY` | twice `MAX_PER_DAY` |
| `MAX_TRANSFERS` | Transfers in one batch, 1 to 28 | `16` |
| `MIN_DELAY_BLOCKS` | Least delay of the payer's proxy, never under 7,200 (the ceiling's window) | `7200` |

`BT_NETWORK`, `BT_WALLET_PATH` and `BT_WALLET_NAME` are read as by the signer.

## Paying through it

On the machine that runs the passes, set the service's client variables
(`RELIQUARY_PAYOUT_SIGNER_URL`, `RELIQUARY_PAYOUT_SIGNER_CA`,
`RELIQUARY_PAYOUT_SIGNER_CERT`, `RELIQUARY_PAYOUT_SIGNER_KEY`) and replace
`--wallet-name` with `--signing-service`:

```bash
reliquary ledger pay --collector-coldkey <collector coldkey> --collector-hotkey <collector hotkey> --payer <payer> --payer-delay 7200 --execute --confirm-rao <rao> --confirm-plan <digest> --signing-service
```

Everything else is the same day as with a wallet: a pass announces, the next
day's pass executes, `publish --execute` follows. `--signing-service` needs
`--payer` and `--payer-delay`, and cannot pay through a proxy without a delay.

With no person, a timer runs `reliquary ledger pay-auto` instead
([`collector-payouts.md`](collector-payouts.md), "A day with no person"). It
pays through this service only, and announces a plan under its own ceiling
(`--max-announce`) without a person's confirmation. Two ceilings then bound
what leaves: that one, per pass, on the machine that runs the passes; and
`MAX_PER_DAY`, per day, here. A compromised client can change the first and
not the second: `MAX_PER_DAY` is the one that counts.

## Reading its state

Over mTLS, `GET /v1/payout/sign/status?limit=<1 to 100>` returns the
configuration, what the last signing request read on the chain, and the
latest announcements (ten unless asked otherwise).

`chain` is not read when the state is asked: it is what the last request to
sign found at its finalized head, and `null` until there is one. It has the
block, `listed` (the announcements the chain listed for the payer), `open`
(the alpha of this journal still executable then, held against `MAX_OPEN`),
and `unknown`: the announcements this journal does not know, each with its
`real` account and `call_hash`, and `listed` (how many times) for a call the
chain lists more than once. Such a call counts in `open` once per copy.
Anything in `unknown` means the payer's key signed outside this service; see
"When a request is refused".

Each announcement has its `batch_id` and `plan_digest` as the client named
them, its `call_hash`, its `transfers` (coldkey and amount in alpha-rao), the
block it was recorded at, the last block its announcement could be included
in, and its state:

| State | Meaning |
| --- | --- |
| `recorded` | Written, about to be signed. It counts against the ceiling. |
| `signed` | Its announcement was signed. It counts, and may be executed. |
| `withdrawn` | Its removal was signed. This signer never executes it; it still counts until its day is over, and stays open while the chain lists it, since a removal signed is not a removal sent and anyone may execute a matured announcement. |
| `unsigned` | Nothing was signed for it. It does not count. |
| `closed` | The same call was announced again after this one could no longer land. It does not count and is never executed. |

The batch's name and the plan's digest are the client's words, kept as given:
they tie this record to the payer's journal and receipts, and prove nothing by
themselves. The hash and the transfers are the service's own composition.

## When a request is refused

`reliquary ledger pay` stops with the service's reason. Nothing was signed.

| Reason | What to look at |
| --- | --- |
| `payout_operation_disabled` | The service's `MODE`. |
| `netuid_denied`, `destination_denied`, `too_many_transfers` | The command's collector, subnet and `--batch-size` against the service's settings. |
| `burn_transfer_not_alone` | A batch names the burn account the release pins (`reliquary/payout_burn_account.py`) beside other destinations. A transfer to it is a batch of its own (collector-payouts runbook, "Automatic burn"); the pass never plans one otherwise. |
| `batch_ceiling_exceeded`, `day_ceiling_exceeded` | The plan against `MAX_PER_BATCH` and `MAX_PER_DAY`. The day's room comes back 7,200 blocks after an announcement, withdrawn or not. |
| `open_ceiling_exceeded` | What stands announced against `MAX_OPEN`: earlier batches are not executed yet. The pass executes what is past its delay before it announces, so this clears by itself when executions are only late; if a batch is never executed, find out why before raising the ceiling. |
| `unknown_announcement_on_chain` | `chain.unknown` in the state: an announcement of the payer that this journal never recorded. Treat the key as used elsewhere until shown otherwise. The collector's coldkey rejects it (`Proxy.reject_announcement`), or replaces the payer (`Proxy.remove_proxy`, a new key, `Proxy.add_proxy`); a journal restored from an old copy is the other cause. Nothing is announced until the chain lists it no more. |
| `announced_more_than_once` | `chain.unknown` shows the call with `listed` above 1: the chain holds several announcements of this batch, and an execution would leave some of them executable again. Withdraw the batch (`reliquary ledger withdraw <batch>`): the next pass removes every copy, and the batch is announced anew. If another account executes it first, the copies still short of their delay stay on the chain: the collector's coldkey rejects them (`Proxy.reject_announcement`). Treat the key as used elsewhere. |
| `payer_proxy_not_as_required` | The collector's proxies on the chain: the payer holds one, of type `Transfer`, with the delay, and no other. |
| `already_announced` | The chain lists this call for the payer: it is executed or removed, not announced again. |
| `announcement_in_flight` | An earlier announcement of this call may still be included, withdrawn since or not: ask again once its era is over. |
| `call_hash_mismatch` | The service and the client read different runtimes: update the older one. |
| `era_not_current` | The client's node or the service's is behind. |
| `batch_not_announced_here` | The batch was announced by another key holder, or already withdrawn or closed. |
| `operation_conflict`, `announcement_conflict` | The same request is still in progress, or its announcement was withdrawn or closed since: the next pass asks again at a new nonce. |

A batch left `prepared` in the payer's journal by a refusal was never sent:
the next pass settles it as such.

## Limits

- The day's ceiling is checked against what this service announced, not
  against the chain: an announcement that never landed counts for a day,
  unless the same call is announced again. `MAX_OPEN` is checked against the
  chain's list as each request to announce reads it.
- The ceilings bound what is announced, not when it is executed: batches
  announced on different days and left standing, up to `MAX_OPEN`, can be
  executed in the same block.
- The service reads the payer's announcements when it is asked to sign, not
  in between: an announcement made with the payer's key by anything else is
  seen, and stops the announcing, at the next request. Nothing alerts before
  that. Its key file must be readable by the service alone.
- The `Transfer` proxy type is wider than what the service composes. On the
  chain it allows `Utility.batch_all` of `transfer_stake`, which is every
  batch here, and also transfers of free TAO, `transfer_stake_and_hotkey` and
  `transfer_gamma` (`ProxyFilterRuntimeApi.get_proxy_filters`, read on the
  main chain at runtime 498). The service signs none of those, but a holder
  of the key could announce one: keep the free TAO of the collector's coldkey
  to what its deposits need. The delay and the rejection apply to them too.
- The rows of the journal do not name the collector. A service pointed at
  another collector with an old journal counts the old rows against its
  ceilings, and refuses to announce while the chain still lists an
  announcement for the old one: start a new collector with a new journal.
- Trust in the signing host is shared with the validator's signer: an
  attacker with root there reads both keys. The delay and the collector's
  coldkey, which is held elsewhere, are what remains.
- A client can make the payer spend its own fee balance, by announcing and
  withdrawing again and again: keep little TAO on the payer.
- An announced call can be executed by any account once its delay has passed.
  The transfers are the announced ones. The payer's journal then finds its
  announcement gone, reads the block it left the chain in, and settles the
  batch on that execution. This service still lists it as `signed`; a day
  of blocks has passed by then, so it no longer counts against the ceiling.
- A surplus burn is not a payer's call: the collector's coldkey signs it.
