# Eval and batch orders on a base market, with a specialist

Eval and batch orders of a listed base run on its per-base market (`reliquary/base_market`), with an optional
uploaded adapter (a specialist). The order control keeps serving every other base. The base market itself is set
up as in [base-market-switch.md](base-market-switch.md). Qwen4-35B-A3B is the only base with adapters and market
orders for now. Agentic (signed-sandbox) orders on a base market: [base-market-agentic.md](base-market-agentic.md).

## 1. Enable a base

| Where | Variable | Value |
|---|---|---|
| admin and RL supervisor | `RELIQUARY_BASE_MARKETS` | the base model id, e.g. `Qwen/Qwen4-35B-A3B` |
| admin | `RELIQUARY_RL_FRONT_URL` | the RL front: the admin reads the base's `/market` signals for an order's deadline (unset: 24 h) |
| RL supervisor (base market process) | `RELIQUARY_AUDIT_EXECUTOR_TOKEN` | the audit executors' bearer (section 2) |
| RL supervisor (base market process) | `RELIQUARY_AUDIT_CARD_UNITS_S` | audit card speed in units/s until a card's is measured (default 40000) |
| admin and RL supervisor | `RELIQUARY_ENV_CATALOG_FILE` | the served env registry catalog, kept by `reliquary registry sync` (serve mode; the RL supervisor's own watch passes it to its children). Mandatory on the new path: see [lora-loops.md](lora-loops.md#the-env-registry-mandatory) |

Restart the admin and the supervisor. Checks:

- `GET /rl/<task>/market` answers `audit_backlog_units`, `audit_oldest_s`, `audit_cards_target`, `audit_cards_live`,
  `audit_cards_release`.
- A new eval or batch order on the base gets `base_market: true` and `deadline_at` in its registry params; the order
  control does not serve it.

Off: remove the base from `RELIQUARY_BASE_MARKETS` on the admin: new orders go the corpus path. Keep it on the
supervisor until the base has no active order and its agentic ones are drained
([taking a base off the list](base-market-switch.md#taking-a-base-off-the-list)).

## 2. Audit executors

The base market says how many cards it wants (`reliquary/base_market/audit_pool.py`); the platform rents to it:

| Signal | The platform |
|---|---|
| `audit_cards_target` | keeps this many cards rented (booting ones count); at least 1 while an eval, batch or agentic order runs on the base; else what is left to audit asks for (the base task included), down to 0 |
| `audit_cards_release` | releases the cards listed (executor ids): drained, no lease left |
| `audit_cards_live` | cards that claimed or heartbeat in the last 120 s; a rented card missing from it is replaced |

- Demand: the units that become ready to audit per second (10 min average) plus the backlog cleared in 5 min, with a
  20 % margin. Card speed: measured per card, the last one known when no card is live.
- The target rises when the need stays above it for 2 min, or at once when an item has been ready for 300 s: at most
  2 cards a step, 5 min between steps, never past the need. It does not rise while the live cards are mostly idle
  (`audit_cards_busy` under 0.5): what waits then is not waiting for a card.
- After 15 min where fewer cards cover the demand under 60 % of their speed, every card past the most needed in that
  time goes, the newest first, once rented 30 min. It gets no new lease and is listed once its leases are done.
- `audit_stalled_s`: how long work has waited with no result. Past 10 min the market logs an `ALERT` every 10 min.
- A lease without a result runs out after 5 min, whether its card is up or not (a heartbeat keeps only the leases it
  names, and the cards name none). Its items go back in line, each then leased alone. One lost alone 3 times, its
  executor errors included, is refused uncharged (`audit_error`) and its slot runs again. The market logs
  `no result from card <id>` at each loss: repeated on one card, replace it.
- The target, the cards and their speed are saved in `base-market.json`: a restart under 15 min keeps them.
  After a longer stop, the target starts at the cards that still answer, and the surplus is released once idle.

Each card runs:

```
RELIQUARY_EXECUTOR_TOKEN=<token> reliquary corpus audit-executor \
  --base-market-url <base market origin> --admin-url <admin origin> \
  --executor-id <id> --model-id Qwen/Qwen4-35B-A3B --model-revision <revision>
```

- `--base-market-url`: the origin only (`https://api.reliqua.ai`, no path) whose
  `/rl/internal/audit/{claim,heartbeat,<lease>/result}` reach the base's market process (it replaces `--control`).
  The executor sends `X-Reliquary-Base: <model-id>@<revision>` on every call (the model alone until it knows the
  revision); the RL front relays by it: `model@revision` exactly, a model alone to its one running revision (409
  `base_ambiguous` when two run, e.g. during a revision change: start cards with `--model-revision`), the only
  running base when the header is absent (409 when several run, 404 when none). Until the market is mapped and up
  behind the front (404, 409, 502, 503, 504) the card's first heartbeat retries with capped backoff (2 s to 60 s).
- `--admin-url`: where the card reports adapter load tests (`POST /admin/v1/adapters/<sha256>/load-test`).
- The token:
  - registered in the admin executors (`POST /admin/v1/executors`, its `token_sha256`) with scope `corpus` or
    `eval`, active, for the base's model and revision: the load-test route refuses any other (401);
  - the same token as `RELIQUARY_AUDIT_EXECUTOR_TOKEN` on the base market process: the audit routes refuse any other
    (401), and refuse everything while it is unset.
- Adapters are cached on the card under `/workspace/adapters` (else `/var/tmp/adapters`), checked against their
  sha256.

## 3. Miners

Minimum miner: a `mine-tinker` build that honours the job fields `draw`, `rollout_start` and `draw_offset` (the
first release built after the LoRA market phase 2 merge). An older miner draws every sequence of a job from slot 0
with the default draw: its redone slots (`rollout_start` > 0) and warped orders fail the audit as draw mismatches. Announce the release before the first market order on a base.

## 4. Upload an adapter

1. The platform puts the PEFT directory as a tar (`adapter_config.json`, `adapter_model.safetensors`) in its
   bucket.
2. `POST /admin/v1/adapters` with `object_key`, `sha256` (of the tar), `model`, `revision`, `account`,
   `visibility` (`private` or `public`). The answer is the entry: `validating`, or `refused` with its `reason`.
3. The next audit card to claim loads it once and reports the load test: `ready`, or `refused` with the card's
   detail. `GET /admin/v1/adapters/<sha256>` reads the entry.
4. An order names it with `adapter: <sha256>` and `account`.

The same bytes uploaded again return the same entry (another account is added to it); the same bytes on another base
answer 409.

## 5. What the console shows on a refusal

The adapter entry's `status: refused` and its `reason`, as the admin wrote it:

| Reason | Meaning |
|---|---|
| `not a LoRA adapter` | unreadable tar, missing or extra files, keys not `lora_A`/`lora_B` weights |
| `unsupported option: <key>` | DoRA, rsLoRA, rank or alpha patterns, `modules_to_save` |
| `pickle weights refused` | weights not in safetensors |
| `rank <r> over 32` | rank above the family's maximum |
| `module not allowed: <module>` | a target outside the family's allowed LoRA targets |
| `unknown module: <module>` / `shape mismatch: <module>` | does not fit the base's weights |
| `non-finite weights`, `too large`, `family not served` | as named |
| the card's detail (e.g. `KeyError: ...`) | the load test failed on the audit card |

An order is refused at intake (400) with: `adapter not ready`, `adapter not yours`, `adapter of another base`,
`adapters need a base market` (the base is not listed), `an adapter order names its account`, or `a market order is
a forced-draw order on a prompt set, pinned to a revision`.

## 6. GPU gate (needs the user's go)

On Qwen4-35B-A3B, one uploaded adapter, 1x H200 miner and 1x H200 audit card:

1. Enable the base (section 1) with `RELIQUARY_BASE_MARKET_PAY=shadow`; start the audit card (section 2) and one
   miner on the minimum release (section 3).
2. Upload the adapter; wait for `ready`.
3. Create one eval order (a frozen set, `samples_per_prompt` > 1) and one batch order (an upload) on it.
4. Pass when:
   - the eval job turns `final` (`GET /admin/v1/jobs/<job>/status`) and grades on every prompt;
   - the batch delivers (delivery v3) every row, its unaudited sequences paid after the 600 s hold;
   - every verdict document carries the adapter's sha256 and no honest sequence is refused;
   - `audit_oldest_s` stays under 300 s.
5. Results go to the lab, not this repo.

The in-process end to end (`tests/unit/test_base_market_phase2_e2e.py`) runs the same flow with fakes at the edges.

## 7. The base task on the market

The base task (`docs/orders.md` section 7) moves from the order control to a base's market with one setting: the
base plan's model. A shard order on a model listed in `RELIQUARY_BASE_MARKETS` (on the admin) is a market order,
served by that market as background work (`reliquary/base_market/base_task.py`); on any other model it stays on the
order control.

Switch to Qwen4:

1. The base is enabled (section 1), its audit cards run (section 2), miners are on the minimum release (section 3).
2. Replace the plan with the market's base (same shards: those already started are skipped, never made again):

   ```
   PUT /admin/v1/base/plan
   {"model": "Qwen/Qwen4-35B-A3B", "revision": "c93e56b88723044caa5fb44d752795e41f7a0cc8",
    "max_new_tokens": 16384, "thinking": true,
    "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
    "shards": [<the same list>]}
   ```

   The sampling is Qwen4's own `generation_config.json` at that revision.
3. The shard running on the order control finishes there (it retires itself once full and drained). To switch at
   once, retire it (`POST /admin/v1/tasks/<task_id>/retire`): its unfinished prompts are dropped, not moved. The
   next shard is created within 300 s on the market.
4. Checks:
   - `GET /admin/v1/base`: `plan.served_by` is `market`; `market` names the running shard and `active` is `null`, so
     the platform rents no order-control audit card for it (the market's audit pool covers it).
   - The shard's registry entry has `pricing: "base"`, `base_market: true`, cap 0, `audit_q` 0.02.
   - `GET /rl/<task>/market`: `queued_units.background` > 0, and the shard is not in `committed`.
   - After its first settled period, the shard's archives carry `tokens_by_hotkey` (the fixed share pays from them).

On the market the base task:

- runs only on the space client jobs leave: a call that has a client job the miner may take gives it no base job; it
  never raises the admission demand nor the intake quotes;
- is taken by any hotkey, with an offer or not, as far as its free tokens and its trust allowance go (refusal
  `not_admitted`), and until its operator holds what it delivers in the time a job should take (refusal `over_batch`,
  never under 192 sequences: `docs/mining-tinker.md`), with no per-hotkey job count; the board holds the leased base
  jobs plus 16 queued per live miner (at least 64, 8192 in all), so the whole fleet gets base work;
- is audited by the market's coordinator at q 0.02 after the market's probation (20 audited sequences at 100 %);
  unaudited sequences pass after the 600 s hold;
- is paid only by the fixed share, on output tokens (no lease price, no work units);
- is retired by the market once drained; the admin then creates the plan's next shard. Once its last period is
  settled the market lets the shard go for good (`final` in its `base-market.json`): never loaded again.
- keeps its state as a journal of changes beside its snapshot (`orders/<task>.journal`, compacted at most once a
  minute when it changed, closed once the order is drained or detached). A broken journal line that is not the last
  leaves the order unattached with an error in the log: restore the file or the snapshot by hand, never delete the
  journal alone.

Back to the order control: put the plan's model back (e.g. Qwen3.8-27B) and retire the market's running shard if it
should stop now. Keep the base listed on the market process until that shard's last period is settled.
