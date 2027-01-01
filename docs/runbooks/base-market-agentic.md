# Agentic orders on a base market

An agentic eval order on a listed base is played by the base market process itself (`reliquary/base_market`): the
orchestrator opens a sandbox session per episode under the validator's key, plays it with the shared episode runner,
and puts each model turn on the base's board as an ordinary job. Miners only see token jobs. Each episode is audited
once, every turn judged on its own draw and its own miner. The base market is set up as in
[base-market-switch.md](base-market-switch.md), its audit cards and miners as in
[base-market-eval-batch.md](base-market-eval-batch.md).

## 1. What is served

- **Signed-sandbox sets only**: an order whose episode has `execution: signed_sandbox` (SWE sets and the signed
  bridged sets, such as Terminal-Bench and the catalogue's agentic versions). The admin gives such an order the base
  market (`base_market: true`); the order control leaves it alone.
- **Replayed suite sets** (`harness: suite`) stay on the order control, even on a listed base.
- An episode job needs `samples_per_prompt` >= 2 (the job contract).
- **Env registry**: the admin and the base market host serve it (`RELIQUARY_ENV_CATALOG_FILE`, kept by `reliquary
  registry sync`), as every host of the new path: [lora-loops.md](lora-loops.md#the-env-registry-mandatory). A
  market order plays a sealed set (its grader and harness are the set's), so the base market resolves no env through
  the code catalog.
- **Episode cap**: an order whose episode `max_total_tokens` is over `RELIQUARY_AUDIT_EPISODE_MAX_TOKENS` (admin,
  default 65536) is refused at intake with 422 `episode_too_long`. Such an order needs a base without a market.

## 2. The orchestrator (base market process)

| Variable | Meaning |
|---|---|
| `RELIQUARY_SANDBOX_VALIDATOR_KEY_FILE`, `RELIQUARY_SANDBOX_VALIDATOR_KEY_ID` | the validator's sandbox key (the corpus validator's settings); sessions are signed with it |
| `RELIQUARY_SANDBOX_VALIDATOR_RETIRED_KEYS` | retired key ids to their public keys, as on the validator |
| `RELIQUARY_SANDBOX_DIRECTORY_*`, `RELIQUARY_SANDBOX_MACHINE_IDS`, `RELIQUARY_SANDBOX_MACHINE_PREFIXES` | the machine directory, as on the validator |
| `RELIQUARY_ORCHESTRATOR_MAX_LIVE` | sessions open at once over every order (default 96) |
| `RELIQUARY_ORCHESTRATOR_MAX_PER_ORDER` | sessions open at once per order (default 32) |

- The orchestrator's sessions are its own: a separate book and store prefix (`reliquary/sandbox/orchestrator-sessions/`
  in R2). The miners' per-hotkey limits (opens per hour, aborts per day, one session per prompt) do not apply.
- Session tokens never leave the process.
- Without the key settings an agentic order on the base waits unattached; the process logs it at each refresh.
- The host also needs:
  - the pinned harness and sandbox client;
  - the env packages of the sets it serves (`reliquary-swe` for SWE, the bridged env packages), or env hub access
    for a customer version. The orchestrator renders each task's prompt and resolves its image itself.
- New episodes start only while the base's pressed queue is under about 10 s of the fleet's rate: episodes in
  progress finish first.
- `GET /rl/<task>/market` shows `episodes_live` and `episodes_cap`. An episode is live from its start, before its box
  exists: `episodes_opening` counts the live ones not open yet, which have no turn to mine. `episodes_opened_at` is when
  one last opened (`null`: none since the process started) and `episodes_refused` the last that did not, its `reason` and
  `at`. `episodes_live` rising and falling back to 0 with an old `episodes_opened_at` means no episode opens:
  - `gateway_unavailable`: the session was granted and the gateway could not prepare the box. The market's log has the
    gateway's answer, the gateway's log its cause.
  - `sandbox_capacity`: no machine takes a session. The market logs `ALERT sandbox machine <id> takes no session: <why>`
    when a machine states a reason (e.g. its provider refuses for credit).
- **Grading:** the same process grades each episode it writes (`SignedEpisodeGrader`, from the signed final). It
  runs with the order's source and needs no setting. The order control does not grade a market order. The admin's
  grading and the export read these grade documents.
- Each turn's pay document is written among the job's verdicts (it names its episode). The customer's counts, the
  grading and the export skip it; the settler pays and settles it.
- A restart releases the sessions left open. Their slots run again as new episodes. The turns miners already
  delivered still go to the audit and are paid once. A turn a miner is still generating is awaited first. Each
  running episode's turns are kept under `<state>/orders/<task>.episodes/` until then.
- A slot whose session is refused 20 times in a row, or for 6 h, is spent, so the order can still finish.
  Capacity and rate refusals (`live_cap`, `sandbox_capacity` and the like) do not count toward the 20; only the
  6 h limit applies to them.
  `task_unplaceable` counts as an attempt at once, and `task_unavailable` from its third refusal.
- A gateway that cannot open a granted episode costs the slot no attempt. It counts toward the 20 only if another
  episode of the base opened since the slot's first refusal in a row: the task is at fault, not the machines. While none
  opens, only the 6 h limit spends a slot, and each order starts one episode at a time, the slot refused longest ago
  first, until one opens on any order of the base.

## 3. Audit executors

An episode's audit item is leased only to an executor whose claim carries the span-draws tag
(`reliquary.corpus-audit/span-draws`). An older executor never gets one, and the episodes wait for a newer one.
**Deploy the audit cards at a build that sends the tag before enabling agentic orders on a base.** Eval episodes
are audited as batch ones: 100 % while a turn's miner is in probation or suspect, else drawn at q (0.2).

A failed turn fails its episode:

- that turn's miner takes the confirmed failure, and its other turns of the episode are forfeited;
- the other miners' turns are paid;
- the slot runs again as a new episode, with the failing miner refused for its jobs.

## 4. Miners

Turn jobs are ordinary jobs: the minimum `mine-tinker` release of
[base-market-eval-batch.md](base-market-eval-batch.md) (`draw`, `rollout_start`, `draw_offset`) serves them.

- A later turn waits up to 60 s for the miner that served the previous one.
- A miner that heartbeats (its lease calls declare its free space, as `mine-tinker` does) and then goes silent for
  60 s loses its leases, and its turn goes to another miner. A silent miner also stops counting toward demand in
  the admission. A miner that never heartbeats keeps each lease to its own expiry.

## 5. GPU and sandbox gate (needs the user's go)

Run on a Qwen4-35B-A3B base market:

- 1x H200 miner on the minimum release;
- 1x H200 audit card at a build that sends the span-draws tag;
- the sandbox machines serving the SWE and Terminal-Bench images.

1. Set the orchestrator's key and caps (section 2) and enable the base with `RELIQUARY_BASE_MARKET_PAY=shadow`.
   Check that `episodes_cap` reads the cap.
2. Create one SWE eval order and one Terminal-Bench eval order (a frozen set, `samples_per_prompt` 2, a few tasks)
   on the base.
3. Pass when:
   - the admin grades each job (`POST /admin/v1/evaluations/<id>/grade` with `source: job` answers 200);
   - both jobs turn `final` (`GET /admin/v1/jobs/<job>/status`) and the market's grader grades every episode from
     its transcript;
   - every turn's verdict document names that turn's miner;
   - no honest turn is refused;
   - `audit_oldest_s` stays under 300 s;
   - `episodes_live` never passes the caps.
4. Results go to the lab, not this repo.

The in-process end to end (`tests/unit/test_base_market_phase3_e2e.py`) runs the same flow with fakes at the
edges.

## Rollback

- New agentic orders: remove the base from `RELIQUARY_BASE_MARKETS` on the admin. Its new orders go to the order
  control.
- Keep the key on the base market process until the base's agentic orders are final. Without it they stop
  starting episodes.
