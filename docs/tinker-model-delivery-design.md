# Tinker order model delivery (design)

Status: design, 2026-12-12. Spans Catalyst (`reliquary/tinker_market`, `reliquary/rl_orders`), the Miles fork
(`miles/tinker`, branch `feat/tinker-mode-verify`) and the platform (`worker/rl-orders.ts`,
`worker/rl-pod-checkpoint.ts`, order page).

## Why

A Tinker order's customer runs the RL loop on their own machine and trains a LoRA on our gateway pod. Every
checkpoint they save lives on that pod's disk (`--tinker-checkpoint-root`), and the platform deletes the pod at the
order's end. The first order (fdb3384c, 2026-12-11, Qwen3.5-9B, 23 steps) lost its model this way: checkpoints
`tinker://model-b5eaea603d53/{weights,sampler_weights}/{000000,000010,000020}` went with the pod, and the order's
`checkpoint` field stayed null.

A customer coming from Tinker expects two things: to download weights with the SDK while the run goes
(`save_weights_external` / `save_weights_for_sampler`, then `get_external_weights_urls`), and to have the model after
the run. Hosted RL orders already deliver their final model (`rl_orders/pod_delivery.py`, platform
`GET /api/v1/rl-orders/<id>/checkpoint`); Tinker orders should get the same, built on the same pieces. The hosted
side may be changed where sharing needs it.

## Goals

- Every checkpoint the customer saves under a name survives the pod: it is copied to our private R2 bucket before the
  save is acknowledged to the SDK.
- During the run, the SDK's download (`get_external_weights_urls` and the sampler-path download) works as on Tinker,
  served from R2, so a download never depends on the pod staying up.
- After the order, the customer downloads any of their saved checkpoints from the order page and the API, for
  **30 days after the order finished** (owner's decision, 2026-12-12). The latest one is shown as "the model".
- If the customer never saved their last steps, the gateway saves one final checkpoint when the order stops, and the
  platform keeps the GPU until that save is in R2 (owner, 2026-12-12).
- The gateway also saves on its own during training (owner, 2026-12-12), so a pod lost mid-run or a customer who
  never saves still leaves a recent model.
- The order's bill is final only once its delivery is recorded, as for hosted orders.

## Non-goals (v1)

- Resuming a run on a replacement gateway pod from the mirrored checkpoints. The layout must allow it later
  (`load_state` from R2); nothing in v1 reads checkpoints back into a pod.
- Full-weight training checkpoints (`config.full_training`): LoRA orders only. A full-training gateway keeps today's
  behaviour and its order delivers nothing (said on the order page).
- Merging the adapter into a full model, pushing to Hugging Face, converting formats. The customer gets the files the
  gateway wrote (PEFT-style adapter for `external_weights`, Miles format for `weights`).
- Ephemeral sampler saves the SDK makes to get a sampling client each step: not mirrored (see Constraints).
  Automatic saves (below) are ours, made at a bounded rate.

## Anti-goals

- A pod holding a bucket key. Pods never get credentials (hosted rule): they get presigned URLs for keys under their
  own order's prefix only.
- One customer reaching another order's objects, or a URL that outlives its purpose by days.
- A save the SDK saw succeed that is not in R2.
- A delivery that blocks or slows the training loop's steps (the per-step sampler saves stay local).

## Approaches considered

1. **Mirror each save through presigned URLs from the market (chosen).** The gateway asks its market for presigned
   PUT URLs (as hosted trainer pods ask their controller, `rl_async_service` `/uploads`, `/reads`, `/deletes`),
   uploads the checkpoint, records it, then acknowledges the save. Downloads are presigned GETs. Survives a pod death
   at any time; reuses the hosted upload pattern and the hosted delivery manifest.
2. **Copy everything from the pod at the order's end.** The supervisor pulls the checkpoint root before the platform
   deletes the pod. Less code, but a pod that dies first loses everything, nothing is downloadable from R2 during the
   run, and it races the platform's teardown. Rejected.
3. **Give the gateway its own bucket key.** Simplest upload path, but breaks the no-credentials-on-pods rule and
   isolation between orders. Rejected.

## Design

### Storage layout (private bucket, `R2_BUCKET_ID`)

```
reliquary/tinker-checkpoints/<task_id>/<model_id>/<kind>/<name>/<commit_id>/<file>   the checkpoint's files
reliquary/tinker-checkpoints/<task_id>/index.json                         the order's checkpoint index (market-owned)
reliquary/rl-delivery/<task_id>/manifest.json                             the delivery manifest (as hosted)
```

One order can train several models at once (`gateway_pod.py` runs `DEFAULT_ADAPTERS = 4` slots; paths are
`tinker://<model_id>/...`), so the layout is keyed by `model_id` (builder check, 2026-12-12; our call).
`kind` is `weights`, `sampler_weights` or `external_weights`; `name` and `commit_id` are the gateway's
(`checkpoint_expiry.py` already keys expiries by commit). A re-save under the same name is a new `commit_id`; the
index points at the live one.

### 1. Market: upload grants and the checkpoint index (`reliquary/tinker_market`)

- Routes, authenticated with the gateway's executor token (`executor_trainer_auth`, as the other
  `/rl/trainer/tinker/*` routes): `POST /rl/trainer/tinker/checkpoints/uploads` (keys -> presigned PUT URLs),
  `.../reads` (keys -> presigned GET URLs), `.../commit` (one checkpoint's record), `.../delete` (one checkpoint).
  Keys are checked against `reliquary/tinker-checkpoints/<task_id>/`; anything else is refused. Reuse the
  presign helpers behind `rl_async_service`'s routes (move them to a shared module if they are private to it).
- `commit` carries `{kind, name, commit_id, files: [{name, size, sha256}], ttl_seconds|null, created_at}`. The
  market HEADs each object, checks the sizes (and sha256 where R2 can confirm it; otherwise trust the gateway's hash
  and let delivery re-hash), then rewrites `index.json` (compare-and-swap on its etag, like the settlement
  document).
- **Commit window after stop** (our call). Once the order stops, the market accepts only the final saves: at most
  one commit per live `model_id`, named `final`, until the gateway reports them done or 10 minutes pass, whichever
  is first. Then the prefix is closed: no grant, no commit. A gateway that dies in that window delivers the latest
  checkpoint it had committed before.
- The market has no R2 client today: it builds one with `pod_delivery.private_client()` and presigns with
  `rl_checkpoint.presigner(client, bucket, ttl, method)` (both public already).
- Uploads stop being granted once the order is stopped and its final save (below) is committed; reads keep being
  granted while the market runs.
- Grants are short (PUT 15 min, GET 1 h): long enough for a large adapter, short enough to stay single-purpose.

### 2. Gateway: mirror on save, download from R2 (Miles fork, `miles/tinker`)

- After a named save commits locally (`save_state`, `save_weights_for_sampler` with a `sampler_path`,
  `save_weights_external`; a sampler save without `sampler_path` is the per-step one, auto-numbered with a
  `sampling_session_id`, and is not mirrored), the gateway asks the market for PUT URLs, uploads each file, posts `commit`, and only then
  completes the SDK future. An upload failure fails the save (the SDK sees an error and may retry), never a silent
  local-only success.
- `external_weights_urls` returns presigned GET URLs from `.../reads` instead of
  `<public_url>/api/v1/external_weights/<token>/...`. In LoRA mode only `external_weights/` paths are downloadable
  through the SDK (sampler paths only with `full_training`, `service.py`); that stays as is. The local download route stays for the market's miners
  (adapters for sampling), which are not part of this.
- `delete_checkpoint` and TTL expiry delete in R2 too (`.../delete`), then locally. `set_checkpoint_ttl` is recorded
  in the index.
- **Final save.** The Miles gateway does not poll the market; the Catalyst wrapper (`tinker_market/gateway_pod.py`)
  reads `GET /rl/trainer/tinker/config` every 60 s, whose `open` flag mixes a stop with a paused admission. The
  config gains a `stopped` field (with its reason); on it, the wrapper asks the gateway (a local admin call) to save
  each live model once, unless its latest named save already holds its last optimizer step: as `external_weights/final`
  where the model family supports the official export (`exports_tinker_names`), else `sampler_weights/final`
  (deliverable from the order page, not downloadable through the SDK in LoRA mode). It mirrors them, reports them
  done, and the gateway stops accepting training calls.

### 2b. Automatic saves during training (Miles fork + wrapper)

- Every 30 minutes of training (counted from the model's last named or automatic save, only if an optimizer step
  happened since), the gateway saves each live model as `auto/<optimizer step>`, in the same format as the final
  save, mirrored like any save. Our call: 30 minutes bounds both the loss on a pod death and the upload volume
  (a few hundred MB per model per half hour).
- Only the two latest automatic saves per model are kept (the older one deleted from R2 and the pod); the
  customer's named saves are never touched. The final save supersedes them.
- They are taken between optimizer steps, queued like any training call, so they never interleave with a step;
  the time they take shows in the step that waits for them.
- They are listed to the customer like their own saves (kind `auto`), and count as "latest" if they are the most
  recent.

### 3. Delivery at the order's end (supervisor, `reliquary/rl_orders`)

Order of events, as hosted (`deliver_order` waits on `admin_final`, `PodDeliveries` holds the platform bill until
the manifest exists): stop, final saves, periods settle (at least one corpus period), bill final, manifest. The order
page gets the model that much after the stop; during that time the SDK downloads from R2 cover the customer.

- A Tinker counterpart of `deliver_order`: once the order's bill is final (`admin_final`) and the market has stopped,
  read `index.json` and write the delivery manifest. No copy: the objects already sit in the private bucket under the
  order's prefix, and nothing can write there any more (no grants after stop).
- The manifest reuses `reliquary/pod-training-checkpoint/v1`'s file shape (artifact id, name, kind, size, sha256,
  8 MiB chunk hashes) with two changes: a new kind `adapter`, and a `checkpoints` list (one entry per saved
  checkpoint: `kind`, `name`, `created_at`, its files) plus `latest` naming the one shown as the model. The delivery
  re-hashes every object while computing chunk hashes; a mismatch fails the delivery (retried, bill held).
- The supervisor's `_deliver_finished` offers Tinker orders too (today it skips them: their spend summary has no
  `latest_checkpoint`).
- An order with no checkpoint at all delivers `no_steps`, as hosted.
- `latest` is the most recent commit across the order's models; the page lists every model's checkpoints.
- The manifest carries `expires_at` = the order's stop (`retired_at` in the registry) + 30 days. It is the one clock:
  the supervisor deletes at it and the platform shows it and answers 410 after it (our call, builder check).

### 4. Platform (`worker/rl-orders.ts`, `rl-pod-checkpoint.ts`, order page)

- Accept the manifest's `adapter` kind and `checkpoints`/`latest`; the order's `checkpoint` field shows `latest`,
  and a new `checkpoints` list shows every checkpoint with its date, kind and size.
- Downloads use the existing chunked, hash-checked route, extended to address a checkpoint by name.
- The page shows the manifest's `expires_at`; after it, the routes answer 410 `expired`.
- `worker/rl-pod-checkpoint.ts` requires exactly one `index` file and at least one `weights` file today: an adapter
  delivery relaxes that for `adapter` kinds.

### 5. Retention

- The supervisor deletes `reliquary/tinker-checkpoints/<task_id>/` and `reliquary/rl-delivery/<task_id>/` at the
  manifest's `expires_at` (an order that delivered nothing: `retired_at` + 30 days), and logs it. A bucket lifecycle rule
  cannot do this: it counts from each upload, not from the order's end.
- A customer TTL shorter than that is honoured (deleted at its expiry, during or after the run).

## Constraints

- **Teardown timing.** Today the platform ends the pod on the first tick the order is not `running`
  (`worker/rl-trainer-fleet.ts` `advanceTrainerPods` -> `endPods`) and revokes its executor token
  (`endTrainerPodsOfEndedOrders`); an order stops on its deadline, its token limit or a cancel. The final save needs
  the pod and its token a few minutes longer.
- **Teardown hold (owner, 2026-12-12).** On stop, the platform keeps the trainer pod and its executor token until the
  market reports the final saves committed (a field of the order's spend summary or `/config`, builder's choice),
  for at most 10 minutes; then it ends the pod as today. The quote includes those 10 minutes of GPU. A hold that
  times out delivers the latest committed save.
- **Ephemeral sampler saves.** The cookbook saves sampler weights every step to get a sampling client. Those must not
  be mirrored (a few hundred MB per step for nothing). The gateway must tell a named, addressable save from an
  ephemeral one; how it does today is for the builder to find (`service.py`, the SDK's
  `save_weights_and_get_sampling_client`).
- Adapter sizes: rank 32 on a 9B model is a few hundred MB per checkpoint; uploads go through R2 in single PUTs below
  5 GB. Larger files (rank 128 on large models) need multipart grants: support it in the grant route if any file can
  exceed 5 GB.
- Tinker SDK version pinned by the client (0.42 in our test): the download responses must keep its shapes.
- Repo artifacts in English; the platform never deploys from main (Worker versions as today).

## Left to the builder

- Module boundaries in Catalyst (a `tinker_market/checkpoints.py` beside the ledger is the obvious place) and whether
  the Tinker delivery extends `pod_delivery.py` or sits beside it.
- Exact route names and payloads, within the rules above.
- Upload concurrency and retries on the gateway.
- Tests: grant key scoping, commit/index CAS, delivery re-hash failure, retention sweep, platform manifest parsing,
  and one end-to-end run on the lab (save, kill the pod, download from R2, deliver after the deadline).
