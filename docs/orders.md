# Orders: batch and evaluation on one path

A customer order (a batch of generations or an evaluation) is one subnet object:

```
order = {source, model, sampling, judge, grade}
```

Batch and eval share the source, the model pin, the forced draw, the job, the miners, the audit and the delivery.
They differ only by settings: an evaluation draws from a frozen set, audits every sample (`audit_q = 1`) and is
graded into a report; a batch audits a share (15 %) and is delivered as samples.

| Customer API          | source                          | grade                     | job id prefix  |
|-----------------------|---------------------------------|---------------------------|----------------|
| `/v1/batches` (file)  | an upload's set                 | none                      | `order-gen-`   |
| batch on an env       | a catalog env range             | none (or annotate)        | `order-gen-`   |
| `/evaluations`        | one of our sets, or an upload's | report                    | `order-eval-`  |

## 1. Sources

Every source but a catalog env range is a **frozen prompt set** in the eval-set format
(`reliquary/eval/prompt_source.py`): `prompts.jsonl` + `set.json` (+ `grading.jsonl` for an evaluation) in the
subnet bucket, named by a job as `eval-set:<set_id>:<n>:<sha256>`. Our eval sets and customer uploads are the same
kind of object; miners fetch the job's lines from its control and never see grading data.

### Uploads (`POST /admin/v1/uploads`)

The platform stores the customer's OpenAI Batch JSONL in its bucket (`batch-inputs/...`) and asks the admin to
ingest it (`reliquary/orders/uploads.py`):

```json
{"object_key": "batch-inputs/<user>/<sha256>.jsonl", "sha256": "...", "model": "org/name",
 "revision": "<40-hex>", "purpose": "batch" | "eval", "grader": "boxed_math_v1", "max_prompt_tokens": 32768}
```

- Lines: `{custom_id, method: "POST", url: "/v1/chat/completions" | "/v1/completions", body}`. Chat lines may be
  multi-turn and carry `tools` and `chat_template_kwargs` (only the template's own variables). Completions take a
  string or a list of token ids.
- The admin renders each line with the revision's chat template and stores **token ids**: miners never render.
- Lines are grouped by sampling (`temperature, top_p, top_k, min_p, max_tokens, seed, n`); each group is one set,
  hence one job.
- A bad line is an error line (`batch-uploads/<upload_id>/errors.jsonl` in the platform bucket), never a failed file.
  Refused per line: greedy, `logit_bias`, penalties, logprobs, `stop`, `stream`, structured output, another model.
- Limits: 50,000 lines, 200 MB per file. Idempotent on the request.
- `purpose: "eval"` needs a `reference` per line and a grader of `orders.graders` (listed, with what each
  reads, by `GET /admin/v1/architectures`). A line whose reference the grader cannot read is `invalid_reference`.
  Each grader reads the answer after the reasoning block; an answer over 100,000 characters scores 0.
  - `boxed_math_v1`: the last `\boxed{}` equals the reference (numbers, fractions, LaTeX values).
  - `exact_match_v1`: the answer, stripped, equals the reference, stripped.
  - `numeric_v1`: reference `"42"`, `"1/3"`, `"2.5e3"` or `"100 ± 5"` (`+/-` too). The answer's last
    `\boxed{}` value, else its last number, within the tolerance, else within 1e-6 x max(1, |reference|).
  - `choice_v1`: reference one letter. The answer's last `\boxed{X}`, else its last `answer is X` /
    `Answer: X`, else an answer that is only `X` (or `(X)`).
  - `json_match_v1`: reference one JSON value, as text. The answer's last ` ```json ` fence, else the whole
    answer, equals it as JSON: key order ignored, `1` equals `1.0`, a boolean is not a number, duplicate keys
    and `NaN` fail.

The answer lists the groups (`set_id`, `prompt_source`, `count`, `sampling`, prompt token counts), the error count
and file, and a preview of the first rows.

## 2. The model

A forced-draw order names `model` and `revision` (40 hex). The admin pins it from its own files
(`reliquary/orders/models.py`), without downloading weights:

- the architecture, which must be in the preset (`SUPPORTED_ARCHITECTURES`);
- the eos token;
- the checkpoint fingerprint, computed from the hub's sha256 of the `*.safetensors` shards (the value miners and
  validators compute over the downloaded files);
- the weight size (at most `MAX_CHECKPOINT_BYTES`) and the context the config declares
  (`max_prompt_tokens + max_new_tokens` must fit).

There is **no qualification** for these orders: the forced draw's thresholds are job parameters (`judge`), so
there is nothing to calibrate per model. Whether an architecture runs alike in miners' vLLM and the validator's
forward is checked once per architecture, before it enters the preset.

## 3. Creating the job (`POST /admin/v1/jobs`)

```json
{"job_id": "order-gen-<id>" | "order-eval-<id>", "model": "org/name", "revision": "<40-hex>",
 "eval_set_id": "<set_id>" | null, "env": "<catalog env>" | "upload",
 "prompt_start": 0, "prompt_count": 1000, "samples_per_prompt": 4,
 "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0},
 "max_new_tokens": 4096, "thinking": false, "draw": "gumbel_max",
 "judge": {"floor_rate": 0.98}, "seed": 7, "max_prompt_tokens": 32768}
```

- `draw` without `qualification_id` selects this path. The older qualified path is unchanged.
- On an upload's group, the order repeats the group's sampling, `max_tokens`, `seed` and `n`
  (`upload_sampling_differs` otherwise).
- An evaluation needs a set with references (ours, or an upload with `purpose: "eval"`).
- The admin writes an order record (`reliquary/order-job/v2`: kind, pin, source, conditions); the order control
  serves the job only if it matches that record (`eval_control.pinned_order_refusal`).
- Slot leases (`corpus.draw_leases`): on a signed-episode job (SWE, TMax) every lease, default or
  auction-shortened, lasts at least the miner's episode deadline (`signed_episode_deadline`: open 900 s +
  sandbox `wall_s` + grading 1800 s + submit 120 s) plus 300 s, i.e. 10,320 s for `wall_s` 7200. Other
  jobs keep `300 + tokens / 10` s (auction: 2× the hotkey's slow delivery, floor 300 s). Each lease
  `granted` / `granted_second` / `taken` / `released` / `expired` logs one INFO line
  (`draw lease <event> job= prompt= slot= hotkey= secs=`); leases are never renewed. A lease past its time is
  `lapsed`: its slot reopens, and its hotkey may still deliver it (accepted at its price, uncharged: `taken ... late`)
  for one more default lease time; it is `expired` and charged once another hotkey takes the slot or that time
  runs out. An auction's per-hotkey lease time keeps the default while the hotkey's live leases are over 10 % of
  its observed deliveries plus those leases (`token_auction.lease_seconds`).

### The payout rail (`payout_rail`)

An order is paid by the weights unless its create names the collector:

```json
{"job_id": "order-gen-<id>", "...": "...",
 "max_price_usd_per_mtoken": {"input": 0, "output": 1.0}, "payout_rail": "collector"}
```

- The registry entry gets `payout_rail: "collector"` and `payout_rail_from`, the work period of the registry
  write. The `201` answers that entry as written: a create that crosses a period boundary names the later
  period. From that period on the weight setter gives the order's archives no weight, and the payer pays its
  settled obligations at J+2 from the collector's stake ([`miner-payouts.md`](miner-payouts.md)).
- The rail is chosen at the create and never changes. A replay answers the stored task with its first period;
  the same order asked on the other rail is refused (409 `task_exists_on_another_payout_rail`).
- It needs `max_price_usd_per_mtoken` (422 otherwise): the payer pays at the rate frozen with the ceiling. The
  base order has no price, so it is never on this rail (422).
- What it pays under never changes after the create: no registry write changes its price ceiling as converted
  (the price per output and per input token, the miner alpha per period they were converted at, the day they
  were set, the USD prices kept beside them) or how it is priced. `tasks set-cap` changes its cap and none of
  these; another price, mode or rate is another order. The CLI declares such an order with its ceiling too
  (`jobs create --payout-rail collector --max-price-alpha-per-mtoken ...`), and refuses it without.
- It is declared only where the admin runs with `RELIQUARY_ADMIN_FLEET_SKIPS_COLLECTOR_RAIL=1` (409 otherwise,
  before anything is written: no order record, no manifest, no task). An order already declared still answers.
  That setting is the deployment's word that every validator with a permit runs a weight setter that gives
  collector-rail tasks no weight: one that does not would pay the order through the weights, and the collector
  would pay it again. `GET /admin/v1/architectures` and `GET /admin/v1/task-catalog` say whether it is set
  (`orders.collector_rail`).
- The create's answer and the job's status name the rail and its first period.

## 4. Audits

The order control loads no model: each audit batch goes to a GPU executor of the order's model, which
scores the forced draw and decides it. `RELIQUARY_ORDER_AUDIT_SCORERS` (default 1) sets how many
executors score each batch; with more than one they must agree.

An operator can set `reuse_auditors_only` on a pinned draw job with a frozen prompt set.
In single-scorer mode it can borrow the existing draw auditor only when no paid audit is waiting
or running on that executor. Its backlog, results and lease time do not contribute to fleet sizing.
The control reports support and the eligible executor identity in its status response.

## 5. Grading and reports

- One set: `POST /admin/v1/evaluations/{eval_id}/grade` with `source: "job"`, as before. The report's
  verification says `sampling_verified: true`, the judge, the draw's randomness and the model pin.
- Several sets: one job and one grading per set, then `POST /admin/v1/evaluations/{eval_id}/combine
  {"parts": [<eval ids>]}` writes one report: the parts' environments side by side, the macro over all of them,
  and each part's manifest hash.

## 6. Delivery (`POST /admin/v1/jobs/{job_id}/deliveries`, `schema_version: 3`)

One delivery for every order (`reliquary/corpus/delivery.py`); the eval grading reads the same passing samples
(`passing_batches`). Version 2 stays the default until the platform asks for 3.

- `format`: `parquet` (one row per completion) or `openai_jsonl` (one line per `custom_id`, its samples as
  `choices`, a `chat.completion` or `text_completion` body by the set's endpoint).
- Each row: ids (`custom_id`, `problem_id`, `prompt_index`, `completion_index`), the draw (`draw_slot`,
  `sample_index`, `seed`), token ids and text, `finish_reason`, `audited` and `draw_match`.
- `include_truncated` (default true: a length-cut answer is a valid sample at that cap), `filter`
  (`none` | `annotate` | `drop`, with the env's grader), `dedupe`.
- `errors-NNNNN.jsonl`: every prompt short of its samples (`draw_unfillable`, `missing_samples`).
- `report.json`: counts, the verification block (draw key, judge, audited share, refusals), and the billing basis:
  verified tokens of delivered rows.

## 7. The base order (pricing `base`)

A permanent generation order on our own prompt stock, at no price: its tokens are paid from the fixed 10 % share
of the miner emission, on since block 9,645,900 (`docs/validating.md`, "The fixed share"). Miners mine it only
when no customer order is reachable (`docs/mining-orders.md`, "Base task"). One base order at a time, one stock
shard per order.

### Registry

- `pricing: "base"` on a corpus-generation task settled by period (`period-ema-v1`). Its cap is 0, and it takes no
  price params: a max price, a USD ceiling or a contract window is refused.
- Pacing params, optional: `auction_initial_leases` (default 64), `auction_backlog_low` (8), `auction_backlog_high`
  (32), as on an auction.
- Audit: `audit_q` defaults to 0.02 and `audit_hold_seconds` to 1800 when absent; declared values stand. Each lease
  is audited at its coldkey's `q`, never under the order's `audit_q`. **`audit_q >= 1` is refused**, and a stored
  base entry with it fails the strict registry parse, so every validator would refuse the registry: never write a
  base entry by hand; always write it through the admin (`POST /admin/v1/jobs`) or the CLI (`tasks set-cap
  --pricing base`), which apply these defaults and checks.
- The order control serves it (an `order-gen-` job), or, when its model is listed in `RELIQUARY_BASE_MARKETS`, that
  base's market as background work (`docs/runbooks/base-market-eval-batch.md` section 7); the corpus control refuses
  pricing `base`.
- Lease time: the default `lease_seconds(job)` (300 s + `max_new_tokens / 10`, about 32 min at 16,384).
- Dropping a base lease is free, and a coldkey a contract still needs is refused `contracted_elsewhere`. A base
  lease dropped on expiry is gone: unlike an auction lease, its late delivery is not accepted.

### Building a stock shard

Run the build on a large-RAM box: it holds every kept prompt and the dedup index in memory.

```sh
uv pip install -e ".[stock]"      # datasketch, for the MinHash dedup
reliquary base-stock build --out /data/base-stock-s7 --total 2000000 --seed 7 --eval-sets /data/eval-sets
reliquary base-stock list /data/base-stock-s7      # the manifest: counts, drops, shard cards
```

- `--eval-sets`: a directory of eval sets (`prompts.jsonl` under it); a prompt sharing a 13-gram with any of them
  is dropped. An eval set that gives no 13-gram (no user turn of 13 words) guards nothing: it is logged and listed
  under `eval_sets_without_ngrams` in the manifest.
- A row carrying its own `license` (Nemotron v2) under a non-commercial or research-only one is dropped
  (`dropped.row_licence`). `--shard-size` is at most 200,000 (the default).
- Nemotron Post-Training v2 is gated on the Hub: accept its terms with the Hugging Face account the build runs as
  (its token), or its chat and multilingual sources fail.
- Shards are eval sets: `base-s<seed>-verifiable-NNNN` (`n` = 4) and `base-s<seed>-open-NNNN` (`n` = 1). Each
  shard card in the manifest has `set_id`, `count`, `n` and `prompt_source = eval-set:<set_id>:<count>:<sha256>`:
  the middle field is the prompt count, **not** the samples per prompt. The order's `samples_per_prompt` must be
  the card's `n`.
- References stay in `grading.jsonl` (validator side); miners get the prompts only.

Publish a shard to the subnet bucket (`R2_*`); a stock shard is an operator set, so it never reaches the platform:

```sh
reliquary eval publish-set /data/base-stock-s7/base-s7-verifiable-0000
```

### Creating the order

Normally by the base plan (next subsection): the admin creates each shard's order itself. By hand, through the
admin (`POST /admin/v1/jobs`, section 3): a pinned forced-draw generation order on the published shard, with
`"pricing": "base"`. It is created already priced base, so no `tasks set-cap` step follows:

```json
{"job_id": "order-gen-base-s7-verifiable-0000", "model": "<teacher repo>", "revision": "<40-hex>",
 "eval_set_id": "base-s7-verifiable-0000", "env": "base",
 "prompt_start": 0, "prompt_count": <card count>, "samples_per_prompt": <card n>,
 "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0},
 "max_new_tokens": 16384, "thinking": true, "draw": "gumbel_max", "pricing": "base"}
```

- The registry entry gets `pricing: "base"`, cap 0 (and floor 0), `audit_q` 0.02 and `audit_hold_seconds` 1800
  (the base defaults; the order record carries the same `audit_q`). An `audit_q` may be given, under 1.
- Refused (422): a cap other than 0, a `max_price_usd_per_mtoken`, `audit_q` 1, an evaluation (`order-eval-`),
  and a base order on anything but a base stock shard (an upload, our eval sets, a catalog env).
- Only the base order draws from a base stock shard (`source_kind: "base_stock"`): any other order on one is
  refused.
- `thinking: true` renders through the model's thinking chat template (`chat-template-thinking-v1`) at its default
  effort: V1 base orders set no effort of their own.
- `samples_per_prompt` must be the shard card's `n` (4 verifiable, 1 open): 422 otherwise.
- One base order at a time: while one is active a second is refused (409, naming the open one; `tasks set-cap
  --pricing base` on another task is refused too). An ended base
  order is retired (by itself once full and drained, or `POST /admin/v1/tasks/<task_id>/retire`), which frees the
  place.

When a shard is exhausted its job completes: leases are refused `job_complete` and its view says `ended` once
every slot is filled (refreshed from the ledger at every autoclose pass, so a slot a failed audit reopens shows
again). Once it is also drained (every submission audited and settled), the order control ends the
order and retires its task by itself (`corpus_autoclose`, every 600 s). Then create the next shard's order the
same way.

### The base plan: one shard after the other

`PUT /admin/v1/base/plan` stores the plan in the subnet bucket (`reliquary/base/plan.json`): the order every shard
is created with, and the shards in the order they run.

```json
{"model": "Qwen/Qwen3.8-27B", "revision": "<40-hex>", "max_new_tokens": 16384, "thinking": true,
 "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
 "shards": ["base-s7-verifiable-0000", "base-s7-open-0000", "base-s7-verifiable-0001"]}
```

- Every 300 s, when no base order is active, the admin creates the first shard of the plan that no registry entry
  names yet, as `order-gen-<set id>`, with all its prompts at its card's `n`. A shard ended and retired is followed
  by the next one with nobody involved.
- A shard not yet published (`reliquary eval publish-set`) holds the walk there: the plan runs in its order.
- A shard whose order cannot be created as the plan says (a job or order record left under other terms by an
  earlier attempt, refused 409) is skipped with an error in the admin log, and the next shard runs: restore its
  order by hand or drop it from the plan. Shard ids are `[a-z0-9][a-z0-9._-]*`, at most 100 characters.
- `"paused": true`, or an exhausted plan, creates nothing. A base order created by hand is left alone: the plan
  waits for it to end. `RELIQUARY_BASE_SUPPLY=0` turns the loop off.
- `GET /admin/v1/base` answers the active base order (job, task, model, revision) and the plan's progress. The
  platform reads `active` to keep one audit card on the base model while a base order is active; a base order its
  market serves is answered under `market` instead (`active` null: the market's audit pool audits it), and
  `plan.served_by` says who serves the plan's next shard (`market` or `order_control`).
- Sampling: Qwen3.8-27B's own (temperature 1.0, top-k 20, top-p 0.95) at its default effort. Measured
  2026-12-02 on the production miner and audit paths: BF16 128/128 samples pass (match at least 0.986); the FP8
  checkpoint fails (74/128 against a BF16 audit), so the base model is the BF16 checkpoint.

## 8. Not yet

- Agentic environments (episodes, sandboxes) as order sources: the source is designed to take them; the
  suite-harness draw is the missing piece.
- Logprobs computed by the validator, Hugging Face push.
- Architectures beyond the preset (Llama, Mistral, Gemma) after a GPU check of each.
