# Phase 4 cleanup: inventory

Status: inventory only. Nothing is deleted until the user approves a list.
Read at `feat/lora-market` 07544749 (2026-12-20). The branch moves; re-run the checks before deleting.

## What phase 4 retires (from the design docs)

| # | Path | Named in |
|---|---|---|
| A | The miner-side agentic path (`miner/harness_episode.py` and what only it uses) | phase 3 design |
| B | The per-order corpus path, for bases that have a market | phase 2 design |
| C | The per-order market command | phase 1 plan |
| D | Duplicate environment catalogs | cleanup brief |

## Method

- An AST import graph of `reliquary/`, `tests/`, `scripts/` and `docker/` (1638 modules): module-level and
  function-level imports, plus dotted `reliquary.*` names in strings (`python -m`, registry strings, patches).
  `cli/main.py` is split per command, since its imports are inside each command.
- Entry points: the 65 commands of `cli/main.py` (the `ledger` group is imported whole), every `__main__`, the Docker entry points (`corpus order-control`,
  `environment.grader.remote`, `signer.server`, `signer.payout_server`, `train-async`, `eval run`), the systemd
  units (`rl supervise`, `ledger scan`, `ledger pay-auto`), and the processes the supervisors start
  (`base_market serve`, `tinker_market serve`, `lora_rl.loop`, `validate` as an RL controller).
- A module is a deletion candidate only when no kept entry point reaches it. Text references (Dockerfiles, CI,
  docs, runbooks, `pyproject.toml`) were grepped apart.
- Not checked: the deployed configuration. Production was not read for this inventory, so every "dead once"
  below names the fact to confirm on the hosts.

## Guard rails

**Files the graders hash** (`eval/protocol.py`: `grader_sha256`, `harness_sha256`, `telecom_renderer_sha256`).
All are byte-identical to `main` today and stay untouched:

`eval/{grading,verifiers_source,sandboxed_runtime,metrics,protocol,agentic,signed_agentic,runner,model_process,platform_client}.py`,
`corpus/export.py`, `environment/registry.py`, `environment/stdio_program.py`, `environment/agentic_swe.py`,
`environment/agentic/{external,runner,types,chatml,renderer,renderers}.py`, `validator/admission.py`,
`sandbox/evaluation_engagements.py`.

Their imports pin 248 modules. In `miner/` these are `suite_episode.py` (`eval/runner.py:235` imports
`suite_stop_ids`), `agentic_episode.py`, `vllm_generation.py`, `vllm_forced_draw_v2.py` and `engine_reaper.py`:
they stay whatever the miner commands become.

**What a weight-only validator reads.** `reliquary validate` reaches 361 modules, among them
`shared/task_registry.py`, `env_catalog.py`, `protocol/environment_catalog.py` and `protocol/rl_prompt_ranges.py`.
None of the deletion candidates of sections A and C is among them.

## Summary

| Path | Dead now | Dead once | Still live |
|---|---|---|---|
| A. Miner-side agentic | nothing | 11 modules (6,426 lines), 361 CLI lines, 2 scripts (900 lines), 4 test files (517 lines) and parts of 49 more (25,078 lines) | 5 pinned modules |
| B. Per-order corpus path | nothing | nothing in this phase | all of it |
| C. Per-order market command | nothing | about 320 lines of `tinker_market/__main__.py`, one supervisor branch, parts of 4 test files | every helper the base market imports |
| D. Env catalogs | one test-only constant (4 lines) | `LEGACY_ENVIRONMENTS`, `BUILTIN_EPISODE_ENVIRONMENTS` | every catalog proper |

By imports, nothing of the four paths is unused today: each is still the served path of some order, or the
documented rollback of the base market.

## A. The miner-side agentic path

### What it is

`miner/harness_episode.py` (188 lines) has one source importer, `miner/signed_episode.py`
(`SignedSweEpisodeRunner`). Two miner flows reach it:

- **Orders**: `reliquary corpus mine-agentic` (agentic eval and batch orders on the order control).
- **RL episodes**: `reliquary mine-episodes`, and the episode branch of `reliquary mine-async`
  (`miner/rl_async.py:miner_generator` -> `rl_async_episodes.build_episode_generator`).

No deployed service reaches these modules: `validate`, `corpus order-control`, `admin serve`,
`base_market serve`, `lora_rl.loop`, `eval run`, `corpus audit-executor` and `mine-tinker` were each checked.
The shared runner the market plays (`reliquary/agentic/runner.py`) does not import them.

### Modules

| Module | Lines | Source importers left once the commands below go |
|---|---|---|
| `miner/harness_episode.py` | 188 | none |
| `miner/signed_episode.py` | 885 | none |
| `miner/agentic_miner.py` | 972 | none |
| `miner/corpus_generate_server.py` | 586 | none |
| `miner/agentic_follow.py` | 616 | `cli/main.py:corpus_mine` (`http_listing`) |
| `miner/episode_mining.py` | 1,039 | `cli/main.py:mine_async` (`parse_harness_env`) |
| `miner/episode_group_miner.py` | 518 | none (a string in `miner/engine.py`) |
| `miner/episode_commit.py` | 251 | none |
| `miner/rl_episode_client.py` | 522 | none |
| `miner/rl_async_episodes.py` | 674 | `miner/rl_async.py:miner_generator` |
| `miner/rl_suite_episodes.py` | 175 | none |
| **Total** | **6,426** | three seams to cut |

Verdict: **dead once** (1) no agentic order is served off a market and (2) no RL task hands episodes to
`mine-async` or `mine-episodes` miners. See "Facts to confirm".

### CLI (`reliquary/cli/main.py`)

| Command or helper | Lines | Verdict |
|---|---|---|
| `corpus mine-agentic` (`corpus_mine_agentic`) | 233 | dead once (1) |
| `_agentic_ask_capacity`, `_agentic_child_argv`, `_follow_agentic_orders` | 44 | only `mine-agentic` uses them |
| `mine-episodes` (`mine_episodes`) | 84 | dead once (2) |
| `corpus mine`: its use of `agentic_follow.http_listing` | a few | edit, the command stays |
| `mine-async`: `--harness-env` and the episode generator | a few | edit, or goes with the old RL miner (below) |

### Scripts

| Script | Lines | Imports from the set | Verdict |
|---|---|---|---|
| `scripts/agentic_miner_smoke.py` | 325 | `agentic_miner`, `corpus_generate_server`, `agentic_episode` | goes with the set |
| `scripts/agentic_corpus_e2e.py` | 575 | `agentic_miner`, `corpus_miner` | goes with the set |

### Tests

- Import only modules of the set (delete with it): `tests/unit/rl_tripwires.py` (295),
  `test_episode_engine_swap.py` (88), `test_harness_episode.py` (94), `test_loopback_signals.py` (40).
- 49 files (25,078 lines) import the set **and** kept modules. Many drive validator code the market still uses
  (signed grading, session issuing, draws) with the miner as the client, so each needs a ruling at deletion
  time: delete when the subject is the miner, rewrite the driver when the subject is kept code. Largest:
  `test_rl_episode_e2e.py` (1,212), `test_rl_episode_wiring.py` (1,048), `test_rl_capacity_attacks.py` (1,019),
  `test_order_compute_dtype.py` (1,016), `test_rl_async_miner.py` (1,006), `test_signed_miner.py` (991),
  `test_signed_episode_e2e.py` (893), `test_open_queue.py` (846), `test_miner_allocation.py` (791),
  `test_rl_episode_miner_side.py` (793). The full list is the output of the simulation (see "Reproduce").
- `test_agentic_shared_modules.py` holds `miner/harness_episode.py` to the shared modules by name: edit.

### Docs and packaging

| File | What refers to the set | Verdict |
|---|---|---|
| `docs/mining-orders.md` | `corpus mine-agentic`, `miner-envs`, the sandbox extra | rewrite with the set |
| `docs/archive/harness-design.md` | the miner loop | rewrite or archive |
| `docs/runbooks/agentic-corpus-swe.md`, `rl-bridged-episode-envs.md`, `evaluation-on-our-validator.md`, `corpus-task-launch.md` | miner agentic commands | edit |
| `docs/archive/rl-async-implementation-map.md`, `docs/archive/next-rl-run-decisions.md` | old RL episode mining | edit or archive |
| `pyproject.toml` extras `sandbox-miner`, `miner-envs` | what an agentic miner installs | dead once (1); `miner/env_packages.py` stays (`customer_env/snapshot.py:199`, `Dockerfile.order-control`) |
| `miner-overrides.txt` | the agentic miner venv | dead once (1) |
| `Dockerfile.miner`, `Dockerfile.miner-qwen4`, their two CI workflows | `corpus mine` images | still live (single-turn orders) |
| `docs/design/*` | history | keep |

### Validator side of miner-run episodes (not file deletions)

The order control and the RL controller still take episodes from miners: `validator/agentic_intake.py` (202),
`signed_intake.py` (270), `episode_intake.py` (499), `episode_admission.py` (428), `rl_episode.py` (204),
`rl_async_episodes.py` (323), `rl_suite_episodes.py` (370), `rl_sandbox_wiring.py` (1,194),
`sandbox/rl_routes.py` (344), `sandbox/rl_quota.py` (750), `sandbox/open_queue.py` (317),
`sandbox/corpus_quota.py` (516). Each is imported by a live app (`validator/corpus_validator.py`,
`validator/service.py`, `validator/rl_async_service.py`, `validator/sandbox_wiring.py`), and
`sandbox_wiring.py`, `signed_grading.py`, `sandbox/sessions.py`, `sandbox/orchestrator.py` are shared with the
base market. Removing them is route removal inside services that stay, on the same condition as the miner side.
Proposed as a second step, after the miner side is gone and with its own inventory.

### Next to it, not named by phase 4: the old RL miner

`mine-async`, `mine` and their modules (`miner/rl_async.py` 1,881, `engine.py` 1,858, `observation_client.py`
570, `checkpoint_identity.py` 193, `rl_pay_client.py` 146, `miner_setup.py` 53; `mine` 220 and `mine_async`
148 CLI lines). The RL supervisor still starts a `reliquary validate` controller for any training task that is
neither a Tinker order nor a market order (`validator/rl_supervisor.py:432-442`), and those controllers serve
`mine-async` miners. `trainer/async_cli.py:343` imports `write_hf_dir` from `miner/rl_async.py`. Needs a ruling
of its own before anything here is touched.

## B. The per-order corpus path

**Still live, all of it.** Evidence:

- The admin sends an order to a market only when its base is listed (`base_market/intake.py:market_bases`,
  `RELIQUARY_BASE_MARKETS`); every other order, agentic ones included, is created as before
  (`admin/service.py`, the `body._market is None` branch) and served by `reliquary corpus order-control`
  (`docker/Dockerfile.order-control:201`) to `corpus mine` / `corpus mine-agentic` miners.
- The base market reuses the path rather than replacing it: `base_market/__main__.py` imports
  `validator/corpus_periods`, `corpus_period_settlement`, `corpus_settlement`, `corpus_registration`,
  `corpus_auditor`, `corpus_validator`, `eval_control`, and the corpus job and record stores.
- The runbooks give the order control as the way back: removing a base from `RELIQUARY_BASE_MARKETS` sends its
  new orders to the corpus path (`docs/runbooks/base-market-eval-batch.md`, `base-market-agentic.md`).
- `reliquary/base_task/` (1,057 lines) is the base plan on the order control; `base_market/base_task.py` is its
  market source. Both run while one plan can sit on either side.

Nothing to remove in this phase. It becomes cleanup material when every served base has a market.

## C. The per-order market command

`python -m reliquary.tinker_market serve --task-id ...`: one market per Tinker order. The RL supervisor starts
it for a Tinker order whose base is not listed in `RELIQUARY_BASE_MARKETS`
(`validator/rl_supervisor.py:423-431`, command built by `tinker_market/task.py:market_command`).

| Item | Lines | Importers | Verdict |
|---|---|---|---|
| `tinker_market/__main__.py:serve` | 64 | the `serve` subcommand | dead once (3) |
| `tinker_market/__main__.py:build_market` | 237 | `serve`; `test_tinker_market_routes.py`, `test_tinker_market_ledger.py`, `test_tinker_market_store.py` | dead once (3); the tests build their app with it and move to `build_base_app` or go |
| `lab_gateway_auth` and the `serve` lab options (`--admit-all`, `--lab-*`) | about 20 | `serve` | dead once (3), and once the lab runs on `base_market serve` |
| `tinker_market/task.py:market_command` | 11 | `rl_supervisor.py:409,428`; `test_rl_supervisor.py:346` | dead once (3) |
| `validator/rl_supervisor.py:423-431` | 9 | - | dead once (3) |
| `Pay`, `managed_loop_secret`, `unmute_logs`, `routing_books`, `routing_strike_mode`, `observe_strikes`, `check_loop_runner`, `settle_cap` | - | `base_market/__main__.py`, `base_market/runtime.py`, `base_market/base_task.py`, `lora_rl` tests | **still live** |
| `mine` and `gateway` subcommands, `tinker_market/{routes,store,jobs,miner,signing,spend,checkpoints,follow,gateway_pod,pricing,task,ledger}.py` | - | base market, `mine-tinker`, gateway pods | **still live** |

(3): every base that takes Tinker orders is listed in `RELIQUARY_BASE_MARKETS`, and the rollback of
`docs/runbooks/base-market-switch.md` ("each order gets its own market again") is given up.

Docs: `docs/runbooks/base-market-switch.md` (the rollback paragraph) and `docs/mining-tinker.md` change with it.

## D. Environment catalogs

Every list of environment names in the repo, and who reads it:

| List | Readers | Verdict |
|---|---|---|
| `environment/registry.py` `ENVIRONMENT_SPECS` (21 specs) | every process (`constants.py`) | live; **hashed**, never touched |
| `protocol/profiles.py` `PROFILES` | `constants.py`, validators, `admin/training.py` | live |
| `protocol/environment_catalog.py` `CODE_ENVIRONMENT_CATALOG` (16 bodies) | admin, order control (`eval_control.py`), `eval/sets.py`, `task_config` -> validators | live; a hand restatement of the profiles, held equal by `test_environment_catalog.py` |
| `env_catalog.py` `CODE_CATALOG` (17 envs with rows) | `corpus/job.py`, `eval/sets.py`, `rl_prompt_ranges.py`, `agentic/blocks.py`, `admin/training.py`, CLI `envs` | live; the fallback under the served registry file |
| `RL_PROMPT_RANGES`, `RL_ONLY_RANGES`, `CORPUS_SERVABLE_RANGES`, `HELD_OUT`, `ORDER_ENVIRONMENTS`, `BRIDGED_EVAL_PACKAGES`, `EPISODE_ENV_PACKAGES` | their modules | derived from `env_catalog` at import: not duplicates |
| `eval/sets.py` `CORPUS_RANGES` and its rulings | disjointness cards | live; hand-kept next to the catalog's batch rows, no sync test found |
| `miner/env_packages.py` `ENV_PACKAGES` (6 pins) | `corpus mine`, `mine-agentic`, `miner-envs`, `customer_env/snapshot.py`, `Dockerfile.order-control` | live |
| `pyproject.toml` `miner-envs` extra | pip | hand copy of `ENV_PACKAGES`, held by `test_miner_env_packages.py`; goes only with path A |
| `env_catalog.py` `LEGACY_ENVIRONMENTS` (10 names) | `test_env_catalog.py` only | no production reader, but it is the guard that every installed env is catalogued: keep, or rewrite the test first |
| `protocol/rl_prompt_ranges.py` `RL_REUSES_CORPUS_ROWS` (1 name) | `test_rl_prompt_ranges.py:45` only | **dead now**; restates the catalog's `shared` ruling. The file is read by validators, so the edit waits for a change that touches it anyway |
| `environment/agentic/suite.py` `BUILTIN_EPISODE_ENVIRONMENTS` (3 envs) | `scripts/qualify_episode_suite.py`, `scripts/emit_episode_determinism.py`, 2 tests | dead once those two scripts go |
| `customer_env/registry.py`, `registry_watch.py`, `snapshot.py`, `served_specs.py`, `pinned_packages.py`, `native_versions.py` | `rl supervise`, `registry sync`, `lora_rl` | live: the served registry |
| `protocol/service_catalogue.py`, `validator/catalogue_activation.py`, `lora_rl/registry_rl.py`, `shared/task_registry.py` | validators, RL loop | live; none lists environments |

With `RELIQUARY_ENV_CATALOG_FILE` set, the rows and bodies of served names come from the file and the two static
catalogs are fallbacks. They are still read without condition for descriptions, `shared` rulings, envs the file
does not serve, and the registry watch's shadow report. The static catalogs become removable only when the
served file is required everywhere and carries those fields: a design change, not a deletion.

Two inconsistencies found on the way (no test ties them): `reliquary-nl2repo` is in `env_catalog` but not in
`ENV_PACKAGES`; `reliquary-automationbench` is in `ENV_PACKAGES` but not in `env_catalog`.

## Found on the way, outside the four paths

- `customer_env/orders.py` (50 lines): no importer, no test, no text reference.
- `customer_env/contract.py` (302): imported by `test_customer_env_contract.py` only.
- `services/curation.py` (91) and `services/heldout_guard.py` (107): imported by two test files only.
- The other modules no entry point imports are reached another way (`python -m` in a runbook, a registry
  string, a Docker `COPY`) and are not dead.

## Facts to confirm on the hosts before any "dead once" becomes "dead"

1. **Agentic orders off a market.** Are agentic eval or batch orders still accepted on Qwen3.5-9B and
   Qwen3.8-27B? If yes, `corpus mine-agentic` and its modules are live.
2. **RL episodes from miners.** Does any RL task still run as a `reliquary validate` controller with
   `mine-async` or `mine-episodes` miners?
3. **Tinker orders off a market.** Is every base that takes Tinker orders listed in `RELIQUARY_BASE_MARKETS`,
   and is the per-order rollback still wanted after the launch?

## Proposed order of removal (each step after its fact is confirmed)

1. Section A, miner side: the 11 modules, the CLI commands, the 2 scripts, the tests whose subject is the miner,
   the docs. In commits by area: orders flow, RL episode flow, tests, docs and packaging.
2. Section C, once the rollback is given up.
3. Validator-side intake of miner episodes, with its own inventory.
4. Section B and the static catalogs, when every base has a market and the served registry is required.

## Reproduce

The inventory was produced by three throwaway scripts kept out of the repo: an import graph (`ast`), a
reachability query per entry point, and a deletion simulation that lists the importers left. Before deleting,
re-run the simulation on the then-current `feat/lora-market`, and check again that the hashed files are
identical to `main` (`git diff --quiet origin/main HEAD -- <file>`).
