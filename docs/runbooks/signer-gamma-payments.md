# Scheduled gamma payments from the signer

The signer can spend the gamma deposit held by its own hotkey at one service on
one subnet, on a schedule. It is meant for a subnet that pays a provider from
its emission: the chain credits the gamma to the owner hotkey's deposit, and
nothing reaches the provider until that hotkey spends it at the provider's
service.

The mode is `disabled` unless the signer's environment says otherwise.

## What it does and what it cannot do

- **No request starts a payment.** The signer decides alone, from its
  configuration, the chain at a finalized block and its journal. The API only
  gained a read-only route, `GET /v1/gamma/pay/status`.
- **One destination.** The subnet, the service hotkey and the url the chain
  holds for that hotkey are fixed in the environment. Each pass reads
  `Services(netuid, service)`; a missing or different url stops the payments.
- **Bounded amounts.** A payment is at most `MAX_PER_SPEND`. Payments planned
  within a day of blocks, plus the life of one extrinsic, total at most
  `MAX_PER_DAY`. When the deposit has a daily spend cap, the lower of the two
  applies, and a cap of 0 pauses the payments. A payment also fits what that
  cap allows at the block it is planned: the chain keeps the cap with a bucket
  that refills by the cap every 7,200 blocks, and refuses a spend above it.
- **Never paid twice.** A payment is written to the journal before it is
  signed and marked as sent before it leaves. It is then settled only by the
  chain's cumulative `GammaSpent` counter for this hotkey at this service, read
  at a finalized block. While one payment is open, no other is planned.
- **A lost answer is not a failure.** The spend is a mortal extrinsic, valid
  for 64 blocks. If the counter has not moved once those blocks are finalized,
  the payment did not land and the next pass may pay again. If the counter
  moved by the full amount, it landed. Anything else needs a person.
- **It shares the lock of every chain write**, so a payment and a weight
  submission never use the hotkey's nonce at the same time.
- **One link message.** The signer signs the provider's message that links its
  hotkey to an account only when the message has the exact configured shape and
  names this hotkey, the pinned account, the pinned subnet and a time within
  the last ten minutes. No other text is signed.

## Before turning it on

1. **Make the provider credit the right account.** A provider usually credits
   gamma to the account linked to the spending hotkey. Link the hotkey at the
   provider first, as described below: a spend made before that may be credited
   somewhere else. The signer cannot check this, since it is not on the chain.
2. **Set a daily spend cap on the deposit** with the coldkey. It limits what a
   leaked hotkey could spend, whatever this service is configured to do.
3. **Run in `observe` for a day.** The signer reads the chain and logs what it
   would pay, without signing anything.
4. **Switch to `live`** with the limits you chose, then restart the signer.

## Settings

All names start with `RELIQUARY_SIGNER_GAMMA_PAY_`. Amounts are decimal gamma
with at most nine decimals. A malformed value stops the signer at start.

| Name | Meaning | Default |
| --- | --- | --- |
| `MODE` | `disabled`, `observe` or `live` | `disabled` |
| `NETUID` | Subnet of the deposit and the service | required |
| `SERVICE` | Service hotkey, ss58 | required |
| `SERVICE_URL` | The url the chain must hold for that hotkey | required |
| `MAX_PER_DAY` | Ceiling over a day of blocks | required |
| `MAX_PER_SPEND` | Ceiling for one payment | `MAX_PER_DAY` |
| `MIN_SPEND` | Smallest payment worth sending, at least 0.1 | `1` |
| `KEEP` | Gamma left in the deposit | `0` |
| `INTERVAL_SECONDS` | Time between passes, 60 to 86400 | `3600` |
| `LINK_ACCOUNT` | The provider account the hotkey may be linked to | unset |
| `LINK_TEMPLATE` | The provider's link message, with four placeholders | unset |

`LINK_ACCOUNT` and `LINK_TEMPLATE` go together. While they are unset the
signer signs no link message.

## Linking the hotkey to the provider's account

The provider issues a short message and credits the account once the hotkey
has signed it. `LINK_TEMPLATE` is that message with `{hotkey}`, `{account}`,
`{netuid}` and `{timestamp}` in place of the four values, for example:

```text
Link hotkey {hotkey} to Example account {account} for SN{netuid} gamma credits at {timestamp}
```

Each placeholder appears once and they are separated by text. Everything else
in the message must match the template character for character.

The provider's API key never goes to the signer. From the control host, which
holds the signer's client certificate:

1. Ask the provider for its link message for the signer hotkey, with the
   provider account's own credentials.
2. Ask the signer to sign it:

   ```bash
   LINK_MESSAGE='<the message>' python - <<'PY'
   import os
   from reliquary.signer.client import RemoteSignerClient

   client = RemoteSignerClient.from_environment(
       network=os.environ["BT_NETWORK"],
       netuid=int(os.environ["BT_NETUID"]),
       repo_id=os.environ["RELIQUARY_SIGNER_REPO_ID"],
   )
   print(client.sign_gamma_link(os.environ["LINK_MESSAGE"]).hex())
   PY
   ```

   The client checks that the signature comes from the expected hotkey. A
   refusal names its reason: `link_message_malformed`, `link_hotkey_denied`,
   `link_account_denied`, `link_netuid_denied`, `link_message_stale` or
   `gamma_link_operation_disabled`.
3. Send the hotkey, the message and the signature back to the provider while
   the message is still valid, then check that the provider lists the hotkey
   under the account.

When the control host cannot be used, step 2 can run on the signer host. The
command applies the same rule and prints the signature:

```bash
docker exec reliquary-signer python -m reliquary.signer.gamma_pay link --message '<the message>'
```

## Reading its state

Over mTLS, `GET /v1/gamma/pay/status` returns the configuration, the last
pass, the open payment and the latest payments. On the host:

```bash
docker exec reliquary-signer python -m reliquary.signer.gamma_pay status
```

The outcome of a pass is one of:

| Outcome | Meaning |
| --- | --- |
| `submitted` | A payment was signed and sent; the next pass settles it |
| `submitted_outcome_unknown` | The answer was lost after sending; the chain will tell |
| `waiting_for_open_payment` | A payment may still land; nothing else is paid |
| `observed` | `observe` mode: a payment would have been made |
| `daily_ceiling_reached`, `deposit_below_minimum`, `no_deposit` | Nothing to pay now |
| `deposit_cap_reached` | The deposit's own cap allows less than `MIN_SPEND` at this block; it refills |
| `service_not_registered`, `service_url_mismatch` | The chain no longer matches the pin |
| `signing_failed` | It failed before anything was signed; it will be tried again |
| `previous_payment_not_included` | The last payment expired unsent; the next pass may pay |
| `review_required` | A payment needs a person, see below |

A payment ends as `finalized` or `failed`. `review` is the third state.

## When a payment needs review

The signer stops paying when it cannot explain the counter:

- the counter moved by less than the amount after the extrinsic expired, which
  means something else spent with this hotkey;
- the counter went back;
- the pinned service was changed while a payment was open;
- the backend answered without reporting a signature.

Look at the hotkey's finalized transactions and at `GammaSpent` for the
service. Then record what you found, as landed or not landed:

```bash
docker exec reliquary-signer python -m reliquary.signer.gamma_pay resolve \
  --payment 12 --as failed --note "no spend in finalized blocks 9625800 to 9625900"
```

Only the payment waiting for review can be settled this way. Settling it as
`finalized` keeps it in the day's ceiling; as `failed`, the amount may be paid
again.

## Limits

- The signer's ceiling counts its own payments. A spend made outside the
  signer with the same hotkey is not counted, and can send a payment to review.
- When the deposit has a cap, the signer reads the cap and its bucket at each
  pass and pays at most what they allow at that block; the rest follows as the
  bucket refills. A cap the signer cannot read stops the payments, with
  `gamma daily spend cap is unreadable` in the log, until the signer is updated.
- A provider's own credit is not read here. Compare the provider's figures
  with `GammaSpent` from the service that consumes the balance.
