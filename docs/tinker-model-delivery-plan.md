# Tinker Order Model Delivery Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Tinker order's checkpoints survive the gateway pod, download through the Tinker SDK from R2 during the
run, and are delivered on the order page for 30 days after it.

**Architecture:** The gateway mirrors each named save (and its own automatic and final saves) to the private bucket
through presigned URLs granted by its market, which keeps the order's `index.json`. At the order's end the platform
holds the pod until the final save is committed, the supervisor freezes the index into a delivery manifest with the
hosted delivery's copy and chunk-hash machinery, and the platform serves it until `expires_at`.

**Tech Stack:** Python 3.12, FastAPI, boto3 (R2, S3 API), pydantic (Catalyst, Miles fork); TypeScript Cloudflare
Worker + Angular (platform).

**Spec:** `docs/tinker-model-delivery-design.md` (approved 2026-12-12). Read it before any task.

## Global Constraints

- Pods never hold a bucket key: only presigned URLs for keys under `reliquary/tinker-checkpoints/<task_id>/`.
- Storage keys: `reliquary/tinker-checkpoints/<task_id>/<model_id>/<kind>/<name>/<commit_id>/<file>` and
  `reliquary/tinker-checkpoints/<task_id>/index.json`; delivery under `reliquary/rl-delivery/<task_id>/`.
- `kind` is one of `weights`, `sampler_weights`, `external_weights`, `auto`.
- Grant lifetimes: PUT 900 s, GET 3600 s. A single file above 5 GiB is refused (no multipart in v1).
- Final-save window after stop: 600 s, one `final` commit per live `model_id`.
- Automatic saves: every 1800 s of training with at least one optimizer step since the model's last save; 2 kept per
  model.
- Retention: `expires_at` = registry `retired_at` + 30 × 86 400 s, written in the manifest; one clock everywhere.
- Platform teardown hold: at most 600 s after the order leaves `running`; the Tinker quote adds 600 s of GPU.
- A save the SDK saw succeed is in R2 and in `index.json`; a failed mirror fails the save.
- Repo artifacts in English. Catalyst `pytest -n 2` at most. Platform: no agent or product name in commits/PRs;
  never deploy from main. Each repo works on its own branch: Catalyst `feat/tinker-delivery` (from `origin/main`),
  Miles `feat/tinker-delivery` (from `feat/tinker-mode-verify`, push to remote `reliq`), platform
  `feat/tinker-delivery` (from `feat/tinker-orders`).

## Review Focus

- A `weights` save under an existing name with `overwrite=True`: a new `commit_id`; the index points at it and the
  old commit's objects are deleted after the index swap, never before.
- The pod dies (or the upload fails) between the PUTs and `commit`: the SDK sees an error, `index.json` is unchanged,
  the orphan objects are deleted by the delivery's sweep of keys not in the index.
- Two commits racing on `index.json` (two models saving at once): both land (CAS retry), neither is lost.
- A commit arriving after the final window closed: refused with 409 `closed`, and the gateway reports the save failed.
- An order that never trained (no commit at all): delivery `no_steps`, platform shows "no model", retention still
  deletes the empty prefix.

---

## Part A: Catalyst (`feat/tinker-delivery`)

### Task 1: Checkpoint index and grants (`tinker_market/checkpoints.py`)

**Files:**
- Create: `reliquary/tinker_market/checkpoints.py`
- Test: `tests/unit/test_tinker_market_checkpoints.py`

**Interfaces:**
- Produces:
  - `PREFIX = "reliquary/tinker-checkpoints/"`, `PUT_TTL_S = 900`, `GET_TTL_S = 3600`, `MAX_FILE_BYTES = 5 * 1024**3`,
    `FINAL_WINDOW_S = 600.0`, `KINDS = ("weights", "sampler_weights", "external_weights", "auto")`.
  - `class CheckpointRefused(ValueError)` with `.code` in `{"scope", "closed", "size", "missing", "conflict"}`.
  - `class OrderCheckpoints(client, bucket: str, task_id: str, *, clock=time.time)`:
    - `object_key(model_id, kind, name, commit_id, file) -> str` (validates every segment; `CheckpointRefused("scope")`)
    - `grant_uploads(keys: list[str], sizes: list[int]) -> dict[str, str]` (presigned PUT, `rl_checkpoint.presigner`)
    - `grant_reads(keys: list[str]) -> dict[str, str]` (presigned GET; keys must be in the index)
    - `commit(record: dict) -> dict` (HEAD every file, check sizes, CAS-swap `index.json`, delete the replaced commit's
      objects after the swap; returns the stored entry)
    - `delete(model_id, kind, name) -> None` (index swap then object deletes)
    - `index() -> dict` (`{"task_id", "models": {model_id: {"<kind>/<name>": entry}}, "closed_at": float|None}`)
    - `stop(now) -> None` (opens the final window), `final_done(model_ids) -> None`, `closed(now) -> bool`
    - `final_state(now) -> str` in `{"running", "pending", "done", "none"}` (`none`: no live model at stop)
  - Entry: `{"model_id", "kind", "name", "commit_id", "created_at", "ttl_seconds", "files": [{"name", "size", "sha256"}]}`.

- [ ] **Step 1: Write the failing tests** (fake S3 client in the test: dict of objects with etags, `put_object`
  honouring `IfMatch`/`IfNoneMatch`, `head_object`, `delete_object`, `generate_presigned_url` returning
  `f"https://r2/{op}/{key}?ttl={ExpiresIn}"`)

```python
def test_keys_outside_the_order_are_refused(): ...      # other task_id, "..", empty segment -> code "scope"
def test_upload_grants_are_put_urls_of_900_s(): ...     # "put_object" in url and "ttl=900"
def test_a_file_over_5_gib_is_refused(): ...            # sizes=[5 * 1024**3 + 1] -> code "size"
def test_commit_checks_each_object_and_records_it(): ...    # missing object -> "missing"; wrong size -> "size"
def test_an_overwrite_points_at_the_new_commit_then_deletes_the_old(): ...
def test_racing_commits_both_land(): ...                # first CAS fails once (412), retried, both entries present
def test_reads_only_for_indexed_keys(): ...             # unknown key -> "scope"; url has "get_object" and "ttl=3600"
def test_after_stop_only_final_commits_until_done_or_600_s(): ...
    # stop(t); commit(name="x") -> "closed"; commit(name="final") ok; final_done([...]) -> final_state "done";
    # stop(t) then clock t+601 -> closed(), final_state "done" if any final else "pending"->"done" by timeout
def test_final_state_none_without_models(): ...
```

- [ ] **Step 2: Run them to see them fail**
  Run: `pytest -q tests/unit/test_tinker_market_checkpoints.py` — Expected: ImportError.
- [ ] **Step 3: Implement `reliquary/tinker_market/checkpoints.py`** to the interface above. The index is one JSON
  object written with `IfMatch` on its etag (create with `IfNoneMatch="*"`), 5 CAS retries then `"conflict"`. Window
  state (`stopped_at`, `final_done`) lives in the index so a market restart keeps it.
- [ ] **Step 4: Run them to see them pass** (same command) — Expected: all pass.
- [ ] **Step 5: Commit** `feat(tinker): an order's checkpoint index and upload grants`

### Task 2: Market routes, stop signal, wiring (`routes.py`, `__main__.py`, `spend.py`)

**Files:**
- Modify: `reliquary/tinker_market/routes.py` (`build_router`, new `checkpoints=` parameter)
- Modify: `reliquary/tinker_market/__main__.py` (`serve`, `build_market`, `upkeep`)
- Modify: `reliquary/tinker_market/spend.py` (`tinker_spend_summary`: `final_saves` field)
- Test: `tests/unit/test_tinker_market_routes.py`, `tests/unit/test_tinker_market_ledger.py`

**Interfaces:**
- Consumes: Task 1 `OrderCheckpoints`.
- Produces (gateway-authenticated like the other `GATEWAY_PREFIX` routes):
  - `POST {GATEWAY_PREFIX}/checkpoints/uploads` `{"keys": [...], "sizes": [...]}` -> `{"urls": {key: url}}`
  - `POST {GATEWAY_PREFIX}/checkpoints/reads` `{"keys": [...]}` -> `{"urls": {...}}`
  - `POST {GATEWAY_PREFIX}/checkpoints/commit` entry -> `{"ok": true, "entry": {...}}`
  - `POST {GATEWAY_PREFIX}/checkpoints/delete` `{"model_id", "kind", "name"}` -> `{"ok": true}`
  - `POST {GATEWAY_PREFIX}/checkpoints/final-done` `{"model_ids": [...]}` -> `{"ok": true}`
  - `CheckpointRefused` -> 409 `{"error": code}` (`scope` -> 403, `size` -> 413).
  - `GET {GATEWAY_PREFIX}/config` gains `"stopped": bool, "stop_reason": str|None`.
  - Spend summary gains `"final_saves": "running"|"pending"|"done"|"none"` (`OrderCheckpoints.final_state`).

- [ ] **Step 1: Failing tests:** `test_checkpoint_routes_need_the_gateway_token` (401 without bearer),
  `test_a_refused_key_answers_403`, `test_config_says_stopped_after_the_deadline` (`stopped` true, reason
  `deadline`, while `open` is false for a pause with `stopped` false), `test_spend_summary_reports_final_saves`.
- [ ] **Step 2: Run** `pytest -q -n 2 tests/unit/test_tinker_market_routes.py tests/unit/test_tinker_market_ledger.py` — Expected: the new tests fail.
- [ ] **Step 3: Implement.** `serve` builds `OrderCheckpoints(pod_delivery.private_client(), os.getenv("R2_BUCKET_ID", "reliquary"), task.task_id)`;
  `upkeep` calls `checkpoints.stop(now)` once `stopped()` first turns true; `build_market` passes it to the router and
  the spend summary. Lab mode (`--admit-all`) without R2: `checkpoints=None`, routes answer 503.
- [ ] **Step 4: Run** the same command — Expected: pass.
- [ ] **Step 5: Commit** `feat(tinker): checkpoint grants and the stop signal on the market`

### Task 3: Delivery and retention (`rl_orders/tinker_delivery.py`, `rl_supervisor.py`)

**Files:**
- Create: `reliquary/rl_orders/tinker_delivery.py`
- Modify: `reliquary/rl_orders/pod_delivery.py` (`_PodManifest` accepts schema v2; `PodDeliveries._from_env` routes
  Tinker entries; `PodCheckpointStore.open_range` unchanged)
- Modify: `reliquary/validator/rl_supervisor.py` (`_deliver_finished` includes Tinker entries; new `_sweep_expired`)
- Modify: `reliquary/admin/service.py` (`/training/{task_id}/checkpoint` and `/files/{artifact_id}` serve Tinker
  manifests; answer 410 `training_checkpoint_expired` after `expires_at`)
- Test: `tests/unit/test_tinker_delivery.py`

**Interfaces:**
- Consumes: Task 1 `OrderCheckpoints.index()`, `object_key`; `PodCheckpointStore._copy`, `_artifact_id`.
- Produces:
  - Schema `reliquary/pod-training-checkpoint/v2`: v1's fields minus `run_id`/`index_sha256` requirements, plus
    `"checkpoints": [{"model_id", "kind", "name", "created_at", "artifact_ids": [...]}]`, `"latest": {"model_id",
    "kind", "name"}`, `"expires_at": float`; `files` kinds add `"adapter"`; v2 needs ≥ 1 file and no `index`/`weights`
    rule.
  - `RETENTION_S = 30 * 86_400`.
  - `deliver_tinker(entry, store: PodCheckpointStore, checkpoints: OrderCheckpoints, *, is_final, final_saves) -> str`
    in `{"delivered", "no_steps", "waiting"}`: waits on `is_final(entry)` and `final_saves in {"done", "none"}`;
    copies every indexed file with `store._copy` (source: the private object), writes the v2 manifest, then deletes the
    `tinker-checkpoints` prefix.
  - `sweep_expired(store, task_ids, now) -> list[str]`: deletes `rl-delivery/<task>/` (and a leftover
    `tinker-checkpoints/<task>/`) once `expires_at` (or `retired_at + RETENTION_S` with no manifest) is past.

- [ ] **Step 1: Failing tests:** `test_delivery_waits_for_the_bill_and_the_final_saves`,
  `test_delivery_lists_every_checkpoint_and_names_the_latest` (latest = max `created_at` across models),
  `test_a_corrupted_object_fails_the_delivery` (sha mismatch -> `CheckpointUnavailable`, no manifest),
  `test_no_commit_delivers_no_steps`, `test_expires_at_is_retirement_plus_30_days`,
  `test_sweep_deletes_after_expiry_only`, `test_v1_hosted_manifests_still_validate`.
- [ ] **Step 2: Run** `pytest -q -n 2 tests/unit/test_tinker_delivery.py tests/unit -k "pod_delivery or rl_supervisor"` — Expected: new tests fail, old ones pass.
- [ ] **Step 3: Implement** to the interface. `_deliver_finished` offers an entry whose `training_order.mode ==
  "tinker"`; `final_saves` is read from the spend summary (`rl_spend.read_spend`). `_sweep_expired` runs once an hour
  over retired Tinker entries.
- [ ] **Step 4: Run** the same command — Expected: pass.
- [ ] **Step 5: Commit** `feat(tinker): deliver an order's checkpoints and drop them after 30 days`

### Task 4: Final save from the pod wrapper (`tinker_market/gateway_pod.py`)

**Files:**
- Modify: `reliquary/tinker_market/gateway_pod.py` (`keep_alive`)
- Test: `tests/unit/test_tinker_market_gateway_pod.py`

**Interfaces:**
- Consumes: Task 2 `config["stopped"]`; Task 6 gateway route `POST http://127.0.0.1:<gateway port>/internal/final_save`
  -> `{"model_ids": [...]}`.
- Produces: on the first config with `stopped: true`, one call to the gateway's final save, then
  `POST .../checkpoints/final-done` with its `model_ids`. A failed call is retried each keep-alive until the window ends.

- [ ] **Step 1: Failing test** `test_a_stopped_config_triggers_one_final_save_and_reports_it` (fake `get`/`post`).
- [ ] **Step 2: Run** `pytest -q tests/unit/test_tinker_market_gateway_pod.py` — Expected: fail.
- [ ] **Step 3: Implement** in `keep_alive`.
- [ ] **Step 4: Run** — Expected: pass.
- [ ] **Step 5: Commit** `feat(tinker): the gateway pod saves once when its order stops`

## Part B: Miles fork (`feat/tinker-delivery`)

### Task 5: Mirror named saves, downloads and deletes from R2

**Files:**
- Create: `miles/tinker/core/mirror.py`
- Modify: `miles/tinker/core/service.py` (`_save_state`, `_save_weights_for_sampler` when `sampler_path` is set,
  `_save_weights_external`, `external_weights_urls`, `_delete_checkpoint`, `_expire_checkpoints`)
- Modify: `miles/tinker/core/types.py` (`GatewayConfig.market_url: str | None = None`)
- Test: `tests/fast/tinker/core/test_mirror.py`, `tests/fast/tinker/core/test_service_mirror.py`

**Interfaces:**
- Consumes: Task 2 routes (bearer = the executor token the market sampler already sends).
- Produces: `class CheckpointMirror(market_url: str, token: str, *, http: httpx.AsyncClient)` with
  `async upload(model_id, kind, name, commit_id, root_dir, files) -> dict` (grants, concurrent PUTs, commit),
  `async read_urls(keys) -> dict[str, str]`, `async delete(model_id, kind, name) -> None`. `None` mirror (no
  `market_url`): today's behaviour.

- [ ] **Step 1: Failing tests:** `test_a_named_save_is_acknowledged_after_its_commit`,
  `test_a_failed_upload_fails_the_save_and_commits_nothing`, `test_per_step_sampler_saves_are_not_mirrored`
  (no `sampler_path`), `test_external_weights_urls_are_r2_get_urls`, `test_delete_and_ttl_expiry_delete_in_r2`.
- [ ] **Step 2: Run** `pytest -q tests/fast/tinker/core/test_mirror.py tests/fast/tinker/core/test_service_mirror.py` — Expected: fail.
- [ ] **Step 3: Implement.** The mirror runs after the local commit and before the result returns; on failure the
  local commit is deleted and the save returns `{"error": ..., "error_category": "server"}`. Keys follow the Global
  Constraints layout with `written.commit_id`.
- [ ] **Step 4: Run** — Expected: pass, and `pytest -q tests/fast/tinker` still passes.
- [ ] **Step 5: Commit** `tinker: mirror named saves to the market's bucket`

### Task 6: Automatic and final saves

**Files:**
- Modify: `miles/tinker/core/service.py` (new `_auto_save_loop`, `final_save`, refuse training after final)
- Modify: `miles/tinker/server/app.py` (`POST /internal/final_save`, bound to the loopback client only)
- Test: `tests/fast/tinker/core/test_auto_save.py`

**Interfaces:**
- Consumes: Task 5 `CheckpointMirror`.
- Produces: `AUTO_SAVE_EVERY_S = 1800.0`, `AUTO_SAVES_KEPT = 2`; `async final_save() -> list[str]` (model ids saved
  or already current); `/internal/final_save` returns `{"model_ids": [...]}` and 403s a non-loopback client.
  Auto saves are `auto/<optimizer step>`; the final save is `external_weights/final` when
  `config.exports_tinker_names`, else `sampler_weights/final`; both queued as barrier units between optimizer steps.

- [ ] **Step 1: Failing tests:** `test_an_auto_save_every_1800_s_only_after_a_step`, `test_only_two_auto_saves_kept`,
  `test_final_save_skips_a_model_whose_last_save_holds_its_last_step`, `test_training_is_refused_after_the_final_save`,
  `test_final_save_route_is_loopback_only`.
- [ ] **Step 2: Run** `pytest -q tests/fast/tinker/core/test_auto_save.py` — Expected: fail.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** — Expected: pass; `pytest -q tests/fast/tinker` passes.
- [ ] **Step 5: Commit** `tinker: automatic saves and the final save`, push to `reliq`, build the gateway image
  (crane layer as for `tinker-gw-32ad69c4-pool2`), note its tag for Task 7.

## Part C: Platform (`feat/tinker-delivery`)

### Task 7: Hold the pod for the final save; quote the hold

**Files:**
- Modify: `worker/rl-trainer-fleet.ts` (`advanceTrainerPods`, `endTrainerPodsOfEndedOrders`)
- Modify: `worker/rl-orders.ts` (`createTinkerQuote`: GPU seconds + 600)
- Test: `scripts/test-rl-orders.mjs`

**Interfaces:**
- Consumes: Task 2 spend summary `final_saves` (through `HttpSubnetAdmin` `trainingSpend`).
- Produces: `TINKER_TEARDOWN_HOLD_S = 600`; a Tinker order not `running` keeps its pods and token while
  `final_saves` is `running` or `pending` and less than 600 s passed since `finished_at`.

- [ ] **Step 1: Failing cases** in `scripts/test-rl-orders.mjs`: pod kept at `pending` + 300 s; ended at `done`;
  ended at `pending` + 601 s; ended at once for a non-Tinker order; a Tinker quote's GPU reservation covers
  `deadline_hours * 3600 + 600` s.
- [ ] **Step 2: Run** `pnpm test:rl-orders` — Expected: new cases fail.
- [ ] **Step 3: Implement.** A spend read failure counts as `pending` (held, bounded by the 600 s).
- [ ] **Step 4: Run** `pnpm test:rl-orders` and `pnpm types:worker` — Expected: pass.
- [ ] **Step 5: Commit** `feat(rl-orders): hold a tinker pod for its final save`

### Task 8: Accept and show adapter deliveries

**Files:**
- Modify: `worker/rl-pod-checkpoint.ts` (schema v2, kind `adapter`, `checkpoints`, `latest`, `expires_at`)
- Modify: `worker/rl-orders.ts` (`podCheckpointSummary`, checkpoint routes: 410 `expired`)
- Modify: `src/app/rl-order-outputs-panel.ts` / `.html` (checkpoint list, expiry date)
- Test: `scripts/test-rl-order-outputs.mjs`, `src/app/rl-order-outputs-panel.spec.ts`

**Interfaces:**
- Consumes: Task 3 schema v2.
- Produces: order view `checkpoint` = `latest`; `checkpoints: [{model_id, kind, name, created_at, size,
  download_path}]`; `checkpoint_expires_at`.

- [ ] **Step 1: Failing cases:** a v2 manifest validates and its `latest` is the order's `checkpoint`; a v1 manifest
  still does; a download after `expires_at` answers 410 `expired`; the panel lists every checkpoint and the date.
- [ ] **Step 2: Run** `pnpm test:rl-orders && node scripts/test-rl-order-outputs.mjs && ng test --watch=false --include src/app/rl-order-outputs-panel.spec.ts` — Expected: fail.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the same — Expected: pass; `pnpm types:worker` passes.
- [ ] **Step 5: Commit** `feat(rl-orders): deliver tinker checkpoints`

## Part D: End to end

### Task 9: Lab run, then production

- [ ] **Step 1:** Lab (proposal of GPU box and price to the owner first): a market in lab mode against a scratch
  bucket prefix, the Task 6 gateway image, the cookbook client for 3 steps with `save_every=1`. Check: each named save
  in `index.json`; `get_external_weights_urls` downloads from R2; kill the pod; the files still download; stop the
  order: the final save lands within 600 s; delivery writes the v2 manifest; the admin route serves a file.
- [ ] **Step 2:** Deploy Catalyst (supervisor overlay image as `-payfix`, new `swap.sh` case), the gateway image
  (Worker var), then the platform Worker (version upload, smoke, deploy) in that order; the market answers 503 on
  the new routes until its image is live, which the gateway treats as "no mirror" only in lab mode, never in an order.
- [ ] **Step 3:** First real order: confirm on the order page the checkpoint list and the expiry date.
