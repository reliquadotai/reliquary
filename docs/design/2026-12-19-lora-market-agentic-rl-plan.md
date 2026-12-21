# LoRA market: agentic RL on the managed loop — implementation plan

Design: `2026-12-19-lora-market-agentic-rl-design.md` (approach B). Tests run with the cookbook on the path
(`PYTHONPATH=<tinker 0.42>:<tinker-cookbook 0.8.0>`); without it the cookbook tests skip. `pytest -n 2` at most.

## Rulings taken while reading the code

- Agentic versions are accepted as **customer versions** (`customer:...`, own or public, `kind: agentic`), the
  hosted training path's rule. A native name whose catalog entry is `episode` or `suite` (SWE, TMax, suites under
  their catalog names) stays refused (`environment_not_single_turn`): no order-time episode block exists for them.
- The turn renderer is the harness turn renderer built from the **order's base model** tokenizer at the order's
  revision (`renderer_for_checkpoint(model files)(policy)`, the RL lease path's), not a renderer pinned by the env
  version. The cookbook renderer cannot play a harness episode.
- Sessions: an engagement book of the loop's own (`LoopEngagements`, kind `orchestrator`), terms from the episode
  block like the RL lease path (`async_episode_policy`, `session_budgets`, the task source's `resolve`); no fake
  `JobSpec`. The issuer is `orchestrator_sessions` with a per-order store prefix and live cap.
- The child already inherits the host env (minus secrets): the supervisor publishes `sandbox: true|false` in the
  runner status, and the admin refuses an agentic mix when the loop host has no sandbox key
  (`environment_sandbox_unavailable`).
- A failed episode raises in the env; the group's strategy is `MinViableGroup(min_successful=2, max_retries=0)`:
  `G-1` trains, under 2 good the group is dropped. A limit end (budget spent, context full, wall cap) scores 0
  (review fix 6).

## Task 1 — admin: accept agentic versions, carry the episode block

Files: `reliquary/admin/training.py`, `reliquary/admin/service.py`, `tests/unit/test_admin_lora_managed.py`.

- `lora_mix_check(..., customer_source=None, customer_identity=None)`: a customer version with `is_agentic` needs
  `max_turns` and `max_new_tokens`; its resolved entry adds `max_turns` and `episode` (`episode_block(...)`, native
  per the training path's rule; a version showing images refused). Refused `environment_sandbox_unavailable` when
  `runner["sandbox"] is not True`. A native env with `max_turns` stays refused.
- Shared helper `agentic_block(env, record, *, model, customer_source, customer_identity)` used by
  `training_entry` too.
- `check_lora_mix` reads the version sources first (`read_version_sources`), a read failure refused
  `environment_not_trainable`.
- Tests: `test_check_agentic_customer_env_carries_its_episode_block` (block, `max_turns`, per-turn length capped),
  `test_check_agentic_needs_max_turns`, `test_check_agentic_needs_the_sandbox`,
  `test_check_refuses_max_turns_on_a_single_turn_env` (existing refusal kept).

## Task 2 — `LoopSpec` episodes

Files: `reliquary/lora_rl/loop.py`, `tests/unit/test_lora_rl_loop.py`.

- `LoopSpec.model_revision: str | None = None`, `episodes: dict = {}` (env name -> episode block);
  `from_admin` reads `model_revision` and each env's `episode`; `from_dict` of an old spec (no new keys) works.
- `cookbook_config` passes `episodes` (JSON), `task_id`, `model_revision`, `max_live_sessions`
  (`(SAMPLING_STEPS_AHEAD + 1) x group_size x groups_per_batch`: the async loop samples two batches at once)
  to the builder; the supervisor's share of `RELIQUARY_LOOP_SESSIONS_MAX` bounds it (review fix 5).
- `stop_reason`'s per-batch reserve uses each env's sampled-token bound (an episode: `min(max_turns x per-turn,
  max_episode_tokens)`).
- Tests: `test_spec_from_admin_carries_episodes`, `test_spec_from_old_dict`, `test_stop_reserve_counts_episodes`,
  `test_cookbook_config_carries_episodes`.

## Task 3 — the bridge and the episode player (`reliquary/lora_rl/agentic_rl.py`)

Tests: `tests/unit/test_lora_rl_agentic.py` (fakes for runner, sessions, renderer; no network).

- `EpisodeBridge(play)`: `start()` runs `play(turn)` as a task and returns the first event; `turn(prompt_ids,
  stop)` (called by the runner's generate) posts a prompt and waits for the action; `step(tokens, stop_reason)`
  hands it back and returns the next event: `("prompt", ids, stop)` or `("done", reward | None)`; `close()`
  cancels a running episode.
- `EpisodePlayer(sessions, runner_factory, prompt_of, job_id, max_episode_tokens)`.`play(index, bridge)`: opens a
  session (capacity or retryable refusals wait `retry_after`, up to `OPEN_WAIT_S`; others fail), runs the runner
  with a generate that refuses a prompt without room (`OverlongPrompt`) and returns `turn_from_tokens(...)`,
  closes the session (`kept=False`), returns the graded final's reward or None.
- `LoopEngagements(views, policy, checkpoint)`: kind `orchestrator`, terms from the env's view.
- Tests: `test_bridge_plays_two_turns_then_reward`, `test_bridge_failed_episode_is_none`,
  `test_bridge_episode_ending_before_a_prompt`, `test_bridge_close_cancels`, `test_player_reward_from_graded_final`,
  `test_player_ungraded_final_fails`, `test_player_waits_on_capacity_then_plays`,
  `test_player_permanent_refusal_fails`, `test_player_overlong_prompt_stops_the_episode`,
  `test_engagement_terms_from_the_block`.

## Task 4 — cookbook classes and the mix

Files: `reliquary/lora_rl/agentic_rl.py`, `reliquary/lora_rl/registry_rl.py`, tests in
`tests/unit/test_lora_rl_agentic.py`.

- `agentic_classes()` (lazy): `AgenticEnv` (`initial_observation` starts the bridge; a first `done` raises
  `EpisodeFailed`; `step` returns reward 0 and the next prompt, or `episode_done` and the reward; a failed episode
  raises), `AgenticGroup` (`group_size` envs, `MinViableGroup(2, 0)`, `cleanup` closes envs, env metric tag).
- `RegistryMixDatasetBuilder` gains `episodes`, `task_id`, `model_revision`, `max_live_sessions`: single-turn envs
  load as today, agentic ones through `agentic_rl.loop_episodes(...)` (task sources, renderers, sessions); the
  schedule sizes them by their task source; `get_batch` yields an `AgenticGroup` for an agentic draw.
- Tests: `test_agentic_env_two_turns`, `test_agentic_env_failed_episode_raises`,
  `test_agentic_group_keeps_g_minus_1_and_drops_under_2` (cookbook's `MinViableGroup` with a fake policy),
  `test_mix_dataset_yields_agentic_groups`.

## Task 5 — sessions, runner, supervisor flag

Files: `reliquary/base_market/__main__.py`, `reliquary/lora_rl/agentic_rl.py`, `reliquary/lora_rl/supervisor.py`,
`reliquary/lora_rl/status.py`, `reliquary/cli/main.py`, tests in `test_lora_rl_supervisor.py`.

- `orchestrator_sessions(..., prefix=, max_live=, engagements=)`; `runner_factory_for(renderer, max_turns)` (the
  base market's factory body, reused).
- `loop_episodes(...)` builds, per agentic env: the block validated, its task source
  (`load_episode_environment`), its policy and renderer, a view; one `OrchestratorSessions` under
  `reliquary/sandbox/lora-loop-sessions/<task>/`, started in the loop.
- Supervisor: `sandbox` (the sandbox key env is set) in the runner status.
- Tests: `test_runner_status_reports_the_sandbox`.

## Task 6 — runbook

`docs/runbooks/lora-loops.md`: one section (the sandbox key on the loops container, the session prefix, what an
agentic order needs).
