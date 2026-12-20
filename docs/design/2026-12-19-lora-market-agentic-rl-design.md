# LoRA market: agentic RL on the managed loop

Status: design, 2026-12-19, approved by the user ("vasy je te fais confiance, faut que ce soit le plus propre
possible"). Parent design (French): https://claude.ai/artifact/4v9TdePyFkDmMoTBrFbhiD. Builds on phase 1 (managed
LoRA RL loop on the per-base market) and phase 3 (agentic episodes, orchestrator sessions).

## Intent

A managed LoRA RL order can train on an agentic version (SWE, TMax, suite and customer agentic versions), not only
on single-turn envs. This is needed at launch. Miners stay fully busy: they never wait on a sandbox, a tool call or
a slow episode, and they never hold env code.

## Goals

- A managed order names agentic versions in its mix (with `max_turns`), next to single-turn envs.
- Each group is `group_size` episodes of one task, played end to end with our harness and sandboxes; its reward is
  each episode's signed grade.
- Every model turn is one sample through the order's gateway, so it is a `pressed` job on the base's market, verified
  in the training pass (per turn, with routing replay on a replay base) and paid by the gateway's verdicts, exactly as
  a single-turn RL sample is today.
- Only model tokens are trained: tool outputs and observations are masked.
- A miner is free between turns: a turn is a job, and the next turn is a new job once the tools have run.

## Non-goals

- A Tinker-style API for researchers' own loops.
- Changes to the Miles gateway, to the market's audit, or to miners.

## Approaches

| Approach | Verdict |
|---|---|
| A. The base market's orchestrator plays RL episodes; the loop pulls finished groups; turns audited by the market's sampled per-episode audit | rejected after reading the Miles gateway: its turns would not be registered samples, so the training pass could not verify them and the market audit would only sample them (q 0.2) after training on them |
| **B. The loop plays the episodes: the cookbook's multi-turn `Env`, each turn sampled through the gateway, the episode run by the shared `EpisodeRunner` on sessions the loop opens** | **chosen**: every turn is a registered sample (the gateway's `SampleRegistry.match` finds each turn inside a multi-turn datum), so verification, routing replay, verdicts and pay are the single-turn path's, unchanged |
| C. Miners run episodes (the old hosted RL path) | rejected: against the parent design (miners never hold env code or sandboxes) |

## How it works

### 1. The order

- `lora_mix_check` (admin) accepts an agentic version (catalog or customer, `kind: agentic`) when the entry gives
  `max_turns`; `max_new_tokens` is then the per-turn cap. Refusals keep their codes (`environment_not_trainable`, ...);
  a single-turn entry with `max_turns` is still refused.
- The managed order row carries, per agentic env, the episode block (`customer_env.rl_episodes.episode_block`: split,
  tools, harness, max turns, per-turn and per-episode token bounds, budgets) so the loop needs no catalog read to play.
- Registry first: each catalog env's row names its native registry version (`version`, from the served registry
  catalog); the loop grades a single-turn env with the registry's served spec (`environment/native_versions.py`).
  The registry is mandatory on this path, with no code-catalog fallback: the admin refuses a managed mix without a
  readable catalog (503 `registry_unavailable`) or with a catalog env it does not serve (422
  `environment_not_in_registry`); the loop supervisor starts no loop without one and does not start an order whose
  env it does not serve. Base market orders play sealed sets and resolve no env through the catalog. The old paths
  (hosted RL controllers, corpus, validator intake, eval runner) keep their code fallback. A native agentic env (SWE, TMax) is ordered under its
  catalog name with `max_turns`; its block is an operator-reviewed template (`RELIQUARY_LORA_EPISODE_TEMPLATES`)
  with the order's turns and per-turn cap. Suites are refused.
- `LoopSpec` gains the episode blocks (`episodes: {env name: block}`), written into `spec.json` by the supervisor.

### 2. The loop's agentic env (cookbook side)

- `RegistryMixDataset` draws agentic envs by their share like single-turn ones; a draw of an agentic env yields an
  `AgenticGroup` (an `EnvGroupBuilder`) for one frozen task of the version, `group_size` envs.
- `AgenticEnv` (a cookbook `Env`) bridges the inverted control between the cookbook (which calls `step(action)`) and
  `EpisodeRunner.run(..., generate=...)` (which calls `generate(prompt_ids, bridged_from)`):
  - `initial_observation()` opens the session, starts the episode task and returns the first prompt the runner asks
    for (`ModelInput` of its token ids) and the renderer's stop ids;
  - `step(action)` hands the sampled tokens back to the pending `generate`, then waits for the runner's next
    `generate` call (returns that prompt as the next observation, reward 0) or the episode's end (returns
    `episode_done=True` and the reward);
  - the reward is the signed final's grade; a limit end (a budget the model spent, the base's context full, the
    loop's wall cap) scores 0, as on the RL lease and base market paths; an episode that ends otherwise without a
    graded final (error, refused session) is a failed episode: the group trains on the others (`G-1`), and a group
    with fewer than 2 good episodes is dropped. The cookbook's constant-reward filter is off
    (`remove_constant_reward_groups` False): a group whose episodes all score the same still trains, so its turns
    are verified and paid.
- The cookbook builds the datums: consecutive turns whose prompt extends the previous context become one datum with
  observation tokens masked; a turn whose renderer re-renders the context becomes its own datum. Either way each
  turn's sample prompt is its datum's prefix, which is what the gateway's registry matches.
- Sessions: the loop opens sandbox sessions with the orchestrator's issuer (`base_market.__main__.orchestrator_sessions`
  logic), under its own session store prefix per order, and closes each at the episode's end. The host's loops share
  one session budget (`RELIQUARY_LOOP_SESSIONS_MAX`, default 96): the supervisor gives each running agentic loop its
  share, at most its need (one per rollout of the batches sampling at once). An episode's wall clock is capped
  (2700 s) so its first turn is still in the gateway's sample registry when it trains. A capacity refusal waits and
  retries; so does a gateway 502/503 before the episode's first model turn (the session is closed and opened again,
  at most 3 times, within the same open wait); after it, the episode is dropped. A permanent refusal fails that
  episode, among them a task resolver the host lacks (`task_resolver_missing`, logged as an error; the supervisor
  reports such a host not sandbox-ready).
- Renderer: the order's base renderer (the loop's `renderer`), never one pinned by the env version.

### 3. Pay and verification

Unchanged from phase 1: each turn is a gateway sample, a `pressed` job; the training forward verifies the turn's span
and posts the verdict; pay follows the verdict.

Turn affinity by prefix continuation (`base_market/continuations.py`): the market records each delivered gateway
sequence (prompt + completion: order, length, prefix hash, sha256, miner, adapter). A new gateway job whose prompt
extends the longest recorded sequence of the same order and adapter is its next turn: it waits `AFFINITY_S` for that
miner, and that miner is paid as input only the tokens past the recorded length. Another adapter, an expired entry
(`CONTINUATION_TTL_S`) or a market restart (entries are in memory) means no match: the whole context is paid.

Turns of a failed episode that are never trained get no verdict and are not paid. Turns of a constant-reward group
are trained (the filter is off), so they are verified and paid.

## Constraints

- Short comments; no pricing rationale and no unpaid amounts in docs, comments or commits.
- No test results or goldens committed. `pytest -n 2` at most.
- The platform's order API and console must allow agentic versions for managed orders (separate repo, after this).

## Left to the builder

- The exact module split on the loop side (`lora_rl/agentic_rl.py` suggested) and the cookbook types it subclasses.
- How the engagement view of the orchestrator issuer is built for an RL order's episode env (no registry job: derive
  it from the episode block).
- Task selection within a version: seeded walk like `MixSchedule.env_order`.

## Prompt selection (2026-12-20)

Each env of the mix is walked whole, pass after pass (`lora_rl/cooldown.py`, `MixSchedule.batch` with the order's
`PromptBook`, saved as `prompt-book.json` in the run's log path). A prompt whose group is solved (every reward 1.0
or more) is blacklisted; every other prompt (signal, or too hard now) comes back on the next pass. A group with the
same reward everywhere moves no weight; it stays in the training pass, which verifies its samples. An env with all
of its prompts solved leaves its slots to the others.
