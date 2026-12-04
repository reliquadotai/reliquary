# The payer's key in the signer

The payer of collector payouts ([`collector-payouts.md`](collector-payouts.md))
is an account that holds a `Transfer` proxy with a delay on the collector's
coldkey. Its key can live in the signer instead of a wallet on the machine
that runs `reliquary ledger pay`. That machine then holds a client certificate
of the signer and no key that moves stake.

The mode is `disabled` unless the signer's environment says otherwise.

## What it does and what it cannot do

- **It signs, it sends nothing.** `reliquary ledger pay` asks for one
  signature per batch over mTLS (`POST /v1/payout/sign`), rebuilds the
  extrinsic from its own composition of the call and that signature, and sends
  it. If the rebuilt extrinsic is not the one the signer signed, nothing is
  sent.
- **Three calls only.** `Proxy.announce` of a batch's hash,
  `Proxy.proxy_announced` of a batch whose announcement it signed, and
  `Proxy.remove_announcement`. It never signs `Proxy.proxy`: no stake leaves
  without the delay.
- **No request carries call bytes.** A request carries destinations and
  amounts. The signer composes the batch itself, a `batch_all` of
  `transfer_stake` from the configured collector hotkey on the configured
  subnet, and refuses when its hash is not the one the client computed.
- **One collector.** The subnet, the collector's coldkey and its hotkey are
  fixed in the environment. The collector's own accounts and the payer are
  refused as destinations.
- **Only under the delay.** Before an announcement or an execution it reads
  the collector's proxies at its finalized head. The payer must hold a
  `Transfer` proxy there, and every `Transfer` proxy it holds must have at
  least `MIN_DELAY_BLOCKS` of delay. A removal needs no proxy.
- **Bounded amounts.** A batch is at most `MAX_PER_BATCH`. The batches
  announced within a day of blocks total at most `MAX_PER_DAY`. A batch counts
  from the moment it is recorded, before its announcement is signed, until its
  removal is signed. An announcement signed twice, because its first extrinsic
  expired, counts twice: leave room for it.
- **Never executed once withdrawn.** The removal of a batch is recorded before
  it is signed. From then on the signer gives no execution of that batch.
- **Mortal signatures.** The era starts at a block the signer has seen final,
  give or take five blocks, and lasts at most 256 blocks.

What it cannot check is that the destinations are the miners the ledger owes.
That stays the computation of `reliquary ledger pay`. A wrong or compromised
client can announce up to the day's ceiling to accounts of its choice; the
announcement then stands on the chain for the whole delay, where the
collector's coldkey can reject it (`Proxy.reject_announcement`) or take the
proxy back. Set the ceiling close to what a day really pays.

## Before turning it on

1. **Create the payer's key on the signer host**, as a second key file in the
   signer's wallet folder, in the same format as its hotkey (sr25519, not
   encrypted, readable by the signer alone). It never leaves the host. Only
   its address is needed elsewhere. It needs no backup: a lost key is replaced
   by a new one and two signatures of the collector's coldkey
   (`Proxy.remove_proxy`, `Proxy.add_proxy`).
2. **Fund it** with a little free TAO: it pays the fee of each extrinsic and
   the deposit the chain reserves per announcement.
3. **Give it its proxy** with the collector's coldkey:
   `Proxy.add_proxy(delegate: <payer>, proxy_type: Transfer, delay: 7200)`.
4. **Initialise the payer's journal** on the machine that runs the passes
   (`reliquary ledger journal-init --payer <payer>`), as for any payer.
5. **Set the limits and switch to `live`**, then restart the signer. It stops
   at start if the key file is not the configured payer.

## Settings

All names start with `RELIQUARY_SIGNER_PAYOUT_`. Amounts are decimal alpha with
at most nine decimals. A malformed value stops the signer at start.

| Name | Meaning | Default |
| --- | --- | --- |
| `MODE` | `disabled` or `live` | `disabled` |
| `NETUID` | Subnet of the collector | required |
| `COLLECTOR_COLDKEY` | The coldkey whose stake is paid out, ss58 | required |
| `COLLECTOR_HOTKEY` | The hotkey that stake sits on, ss58 | required |
| `PAYER` | The payer's address, ss58 | required |
| `KEY_NAME` | Name of the payer's key file in the signer's wallet (`BT_WALLET_PATH`/`BT_WALLET_NAME`/`hotkeys/`) | required |
| `MAX_PER_DAY` | Ceiling of the batches announced over a day of blocks | required |
| `MAX_PER_BATCH` | Ceiling of one batch | `MAX_PER_DAY` |
| `MAX_TRANSFERS` | Transfers in one batch, 1 to 28 | `16` |
| `MIN_DELAY_BLOCKS` | Least delay of the payer's proxy | `7200` |

## Paying through it

On the machine that runs the passes, set the signer's client variables
(`RELIQUARY_SIGNER_URL`, `RELIQUARY_SIGNER_CA`, `RELIQUARY_SIGNER_CERT`,
`RELIQUARY_SIGNER_KEY`) and replace `--wallet-name` with `--signing-service`:

```bash
reliquary ledger pay --collector-coldkey <collector coldkey> --collector-hotkey <collector hotkey> --payer <payer> --payer-delay 7200 --execute --confirm-rao <rao> --confirm-plan <digest> --signing-service
```

Everything else is the same day as with a wallet: a pass announces, the next
day's pass executes, `publish --execute` follows. `--signing-service` needs
`--payer` and `--payer-delay`, and cannot pay through a proxy without a delay.

## Reading its state

Over mTLS, `GET /v1/payout/sign/status` returns the configuration and the ten
most recent announcements with their state:

| State | Meaning |
| --- | --- |
| `recorded` | Written, about to be signed. It counts against the ceiling. |
| `signed` | Its announcement was signed. It counts, and may be executed. |
| `withdrawn` | Its removal was signed. It no longer counts and is never executed. |
| `unsigned` | Nothing was signed for it. It does not count. |

## When a request is refused

`reliquary ledger pay` stops with the signer's reason. Nothing was signed.

| Reason | What to look at |
| --- | --- |
| `payout_operation_disabled` | The signer's `MODE`. |
| `netuid_denied`, `destination_denied`, `too_many_transfers` | The command's collector, subnet and `--batch-size` against the signer's settings. |
| `batch_ceiling_exceeded`, `day_ceiling_exceeded` | The plan against `MAX_PER_BATCH` and `MAX_PER_DAY`. The day's room comes back 7,200 blocks after an announcement, or when it is withdrawn. |
| `payer_proxy_missing_or_delay_too_short` | The collector's proxies on the chain. |
| `call_hash_mismatch` | The signer and the client read different runtimes: update the older one. |
| `era_not_current` | The client's node or the signer's is behind. |
| `batch_not_announced_here` | The batch was announced by another key holder, or already withdrawn. |
| `operation_conflict`, `announcement_conflict` | The same request is still in progress, or its announcement was withdrawn since: the next pass asks again at a new nonce. |

A batch left `prepared` in the payer's journal by a refusal was never sent:
the next pass settles it as such.

## Limits

- The ceiling is checked against what this signer announced, not against the
  chain: an announcement that never landed still counts for a day.
- The signer does not watch the chain for announcements made with the payer's
  key by anything else. Its key file must be readable by the signer alone.
- A client can make the payer spend its own fee balance, by announcing and withdrawing
  again and again: keep little TAO on the payer.
- A surplus burn is not a payer's call: the collector's coldkey signs it.
