# Running a Reliquary Validator

Operational guide for running a validator on subnet 81. Both modes deploy via Docker.

Validators run in weight-only mode: a CPU box that reads the shared task registry and the period
archives, recomputes the weight vector under the same replay rules as every other validator, and submits it.
No GPU. Watchtower keeps the container on the latest release.

---

## Weight-only quickstart (5 minutes)

You need:

- A Linux host with Docker 24+ and the Compose plugin.
- A Bittensor wallet registered on netuid 81 (only the hotkey reaches this box — coldkey stays offline).
- R2 read credentials for the shared registry and all tasks' payment archives.

The credentials must support object reads of `reliquary/tasks/registry.json`
and `reliquary/tasks/admission.json` (the corpus admission overlay), listing
`reliquary/tasks/` to discover task namespaces, and listing and reading archives
under `reliquary/dataset/window-`,
`reliquary/tasks/<task_id>/dataset/window-`, and
`reliquary/corpus-periods/<task_id>/`. Access to only the legacy window prefix
cannot replay the complete shared task set. No R2 write access is required.

```bash
git clone https://github.com/reliquadotai/reliquary.git
cd reliquary/docker
cp .env.example.weight-only .env
# Edit .env with your values (see "What goes in .env" below)
export BT_WALLETS_DIR=/path/to/validator-signing-wallets
docker compose -f docker-compose.weight-only.yml up -d
```

Watchtower checks `latest` every five minutes and pulls and restarts the
validator when that tag changes. Publishing a revision tag alone does not
update `latest`.

### Update an existing weight-only validator

Use `ghcr.io/reliquadotai/reliquary-validator:latest` for the public weight-only
release. Keep your existing wallet mount, R2 credentials and `RELIQUARY_TRAIN=0`.
From your existing `reliquary/docker` deployment directory, update immediately:

```bash
docker compose -f docker-compose.weight-only.yml pull reliquary-weight-only
docker compose -f docker-compose.weight-only.yml up -d reliquary-weight-only
docker logs --since 10m -f reliquary-weight-only
```

Check the revision actually running:

```bash
docker exec reliquary-weight-only cat /opt/reliquary/.build-revision
```

For Kubernetes, set the validator container's `image` to
`ghcr.io/reliquadotai/reliquary-validator:latest` and `imagePullPolicy: Always`
in your existing workload manifest, apply it, then restart that workload.
`Always` checks the image when a container starts; it does not replace running
pods when a tag changes. For a Deployment (replace both placeholders):

```bash
kubectl -n <namespace> rollout restart deployment/<deployment>
kubectl -n <namespace> rollout status deployment/<deployment>
kubectl -n <namespace> logs deployment/<deployment> -c <validator-container> --since=10m
```

A successful submission logs both `set_weights OK` and `Submitted weights:`.
After startup, submission waits only for chain eligibility before joining the
normal epoch cadence. A startup message alone does not prove weights were sent.
Submission success does not establish the consensus weight or miner emission:
archive entry, the next eligible submission, commit-reveal where enabled, and
native subnet epoch settlement are separate stages. Verify finalized chain
state after those stages; restarting does not advance their timing.
If restarts continue, inspect the container's previous termination reason and
logs; a restart alone does not establish an out-of-memory failure.

Unused reward mass continues to burn dynamically. The default destination is
the subnet owner hotkey's current UID, resolved from the metagraph. Leave
`RELIQUARY_UID_BURN` unset unless deliberately overriding this destination.
An ordinary validator's self-weight is masked by chain consensus and does not
implement burn.

### The collector and its tiers

Part of the unused mass can go to a collector hotkey instead of the burn. The
collector's hotkey (`PAYOUT_HOTKEY`) and its tiers (`PAYOUT_TIERS`: each a
fraction of the unused mass and the chain block it takes effect from) are code
constants in `reliquary/constants.py`; no environment variable sets them. The
schedule in the current release is 1 % from block 9,649,458, then 100 % from
block 9,649,819.

- Each tier ships in a release at least two tempos before its activation
  block. Every validator holding the release switches in the same epoch, the
  one its activation block falls in, whenever the validator restarted.
- Stay on the current release while tiers roll out. A validator on an older
  release routes differently from the others from the activation epoch on,
  and Yuma consensus clips it. A validator without watchtower must be
  restarted on the release before the activation block.
- Leave `RELIQUARY_UID_BURN` unset during tiers: it moves the burned remainder
  on one validator only, which the others then outvote.
- The collector's hotkey and its policy (what it receives, pays, burns and
  keeps, and how to check it) are in [`collector.md`](collector.md).

### The fixed share

A fixed share of the miners' emission (`FIXED_SHARE`, 10 %) goes to hotkeys in
proportion to their verified output tokens (design 2026-11-29, section 8). It
is off until `FIXED_SHARE_ACTIVATION_BLOCK` is set in `reliquary/constants.py`,
and that ships the way a collector tier does: in a release at least two tempos
ahead of its block.

- For now the share is paid per token, every model alike: a token from a 9B
  model counts the same as a token from a 27B model (ruling R34). A per-model
  rule will come later.
- The split reads each period archive's `tokens_by_hotkey`: the passed output
  tokens per hotkey, on every rail (the collector's and the base task's
  included). A customer's job on a base market counts in work units instead,
  which weigh a long sequence more. An archive without `tokens_by_hotkey` counts nothing.
- The tasks are clamped to 1 − `FIXED_SHARE`, and the fixed share itself is
  never clamped. The collector's tier applies to 1 − `FIXED_SHARE` − the
  tasks' total. A period with no tokens burns its share.
- What the clamp cuts from each hotkey is paid by hand. With the share on,
  the weight setter writes one file per epoch it submits to
  `$RELIQUARY_STATE_DIR/weight-overflow/<epoch block>.json`: per hotkey the
  pool share cut and its alpha, and the `weight_period` its weights replayed.
  The list is empty when nothing was cut. An epoch whose weight-set abstains
  or fails gets a marker instead (`"previous_vector_stands": true`): the chain
  keeps that validator's previous vector, so its previous list still holds.
  A cut is also logged at WARNING.
- Known gap: tokens of a period that writes no archive are never in the split.
  A non-base task with cap 0, or a period whose pay budget is already spent
  (pool 0), settles its verdicts without an archive, so their passed tokens
  are not counted. The base task always archives.

#### Activating the fixed share

In this order:

1. **Check the archives.** Recent period archives of every live task carry
   `tokens_by_hotkey`. One without it counts nothing in its period.
2. **Pick the activation block** at least `REPLAY_DEPTH` periods (24, about
   29 h) after the release whose settler writes `tokens_by_hotkey` is live.
   Earlier, the first active epochs replay periods whose archives carry no
   token counts.
3. **Make room for the share.** Lower the registry caps and the admin's
   `pool_max` so that the tasks' caps sum to 0.9 or less. Otherwise the clamp
   cuts every epoch, and the cut is paid by hand.
4. **Designate one validator for the overflow files**, the owner's, and say so
   in the release notes. Every validator writes its own files, but they agree
   only while their vectors agree; the manual payout reads one validator's
   files, never a merge. Copy its `weight-overflow/` directory to the payer's
   machine before each pass, and reconcile with
   `reliquary ledger report --chain --overflow-dir <that copy>`: the report
   then credits the clamp's cut (a hotkey's cut is owed by hand, not by the
   chain). Without `--overflow-dir` the report says the clamp is not modelled,
   and a hotkey the clamp cut shows a gap.

### What goes in `.env`

The example file is annotated. The required keys:

```bash
BT_NETWORK=finney
BT_NETUID=81
BT_WALLET_NAME=<your-wallet-name>
BT_HOTKEY=<your-hotkey-name>

RELIQUARY_TRAIN=0                          # weight-only mode — DO NOT change

R2_ACCOUNT_ID=...
R2_ACCESS_KEY_ID=...
R2_SECRET_ACCESS_KEY=...
R2_BUCKET_ID=reliquary
R2_ENDPOINT_URL=https://<account>.r2.cloudflarestorage.com
```

`RELIQUARY_TRAIN=0` is what makes this a weight-only deployment — the entrypoint reads it and starts in the right mode. **Leave it at `0`: the trainer mode is retired.**

Existing deployments do not need a new wallet-path variable. `BT_WALLETS_DIR`
is still the host-side credential source. `BT_WALLET_PATH` is optional and
only changes the in-container mount target for custom deployments.

### Verify it's running

1. Check the running image's build revision with the command above against the
   intended release; a downloaded image does not establish the running revision.
2. Confirm R2 listing and object reads cover every prefix above, then inspect
   replay logs for unreadable registry or archive errors before expecting a
   complete weight vector.
3. Check successful submission separately from finalized revealed weights and
   actual miner emission after the normal chain settlement stages.

```bash
# Validator container is up and submitting weights
docker logs -f reliquary-weight-only

# Watchtower is polling GHCR
docker logs watchtower | tail -20
# Expect periodic "Checking containers for updated images" lines
```

---

## Sanity checks

Look for `set_weights OK` followed by `Submitted weights:` once per subnet epoch, and verify that the
validator's on-chain last-update block advances. Startup logs alone are insufficient.

---

## Troubleshooting

| Symptom | What to check |
|---|---|
| `BT_WALLET_NAME is required` at startup | `.env` not loaded or variable empty. Confirm `env_file: .env` resolves and the file is in the same dir as the compose file. |
| Container restarts in a loop | `docker logs <container>` — usually invalid R2 credentials, or wallet mount path wrong. |
| Weight-only: no weight submissions logged | Check `validator_permit` in the metagraph. Without it, `set_weights` is a no-op. |
| Watchtower never updates | Check the `com.centurylinklabs.watchtower.enable: "true"` label survived your edits to the compose file, and that watchtower itself is running (`docker ps`). |


---

## Security notes on signing credentials

The compose files mount the validator signing credential directory
**read-only**. Even if the container were compromised, it could not write
to that mount.

What goes there:

- `coldkeypub.txt` — public coldkey, fine to expose.
- `hotkeys/<your-hotkey>` — private signing key. Required.

What must NOT be there:

- The `coldkey` private file. Keep it on a separate machine entirely.

A safe layout is a dedicated validator-signing directory containing only
the public coldkey file and the required hotkey file. Keep any coldkey
private material outside this directory and off the validator host.
