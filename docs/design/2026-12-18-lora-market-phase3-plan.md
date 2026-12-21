# LoRA Market Phase 3 (Agentic Episodes on the Per-Base Market) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Agentic eval orders and our agentic batch jobs on a base with a market are played by our orchestrator with the existing harness. Each model turn is a market job (affinity to the previous turn's miner); the episode is audited once over its final transcript; each turn is paid at its miner's offer.

**Architecture:** The orchestrator is a job source inside the base market process (the same process as phase 2's order source; ruling below). It reuses the harness loop through a runner extracted from `miner/harness_episode.py`, with an injected `generate` that submits a `SampleJob` and awaits its result. Sandbox sessions are opened under the orchestrator's own identity. Episode records are written in today's trajectory-submission shape, so grading (`SignedEpisodeGrader`) and delivery (`episode_row`) are unchanged.

**Tech Stack:** Python 3.11+, asyncio, FastAPI, the reliquary-harness / reliquary-sandbox client (pinned commit 745eae3), pytest.

**Spec:** `docs/design/2026-12-18-lora-market-phase3-design.md`. Phase 2 plan and code: `docs/design/2026-12-18-lora-market-phase2-plan.md` (order source `reliquary/base_market/orders.py`, audit coordinator `reliquary/base_market/audit.py`, draw `reliquary/base_market/draw.py`, adapters registry).

## Global Constraints

- **Miner contract:** additive job fields only. `draw_offset` (phase 2 Task 3) and `rollout_start` already exist. Miners never see env code, sessions, record 0 or text.
- **Turn jobs:**
  - `num_samples = 1`.
  - `max_tokens = min(max_tokens_per_turn, max_total_tokens - tokens so far)`.
  - `stop = renderer.stop_ids`.
  - Class `elastic` for turn 0, `pressed` for later turns.
  - `nonce = order_nonce(order, prompt_index, seed)` with `rollout_start` = the episode's sample slot.
  - `draw_offset` = completion tokens generated earlier in the episode.
  - `episode_id`, `turn`, `prev_miner`, `prev_context_len` set.
- **Affinity:** `AFFINITY_S = 10.0`. A job with `prev_miner` is leasable only by that miner until `created + AFFINITY_S`, or earlier if that miner is silent under phase 1's 60 s rule.
- **Sessions:**
  - The orchestrator identity is the validator key, and sessions are opened through `SessionIssuer` with engagement kind `orchestrator`.
  - Caps: `RELIQUARY_ORCHESTRATOR_MAX_LIVE` (default 96) and `RELIQUARY_ORCHESTRATOR_MAX_PER_ORDER` (default 32).
  - Miner per-hotkey limits do not apply to it. Session tokens never leave our host.
- **Audit:**
  - One item per episode (final tokens, one span per turn with its own draw spec and miner).
  - A failed span → the episode fails, that turn's miner takes the confirmed failure, the other turns are paid, and the slot is re-run as a new episode with the failing miner refused for its jobs.
  - Evals 100 %, batch at q after probation.
- **Pay:** each turn job is a phase 1 delivery (units with the turn's input rule, at its miner's offer), paid when the episode's verdict is written (a passed span of a failed episode is paid).
- **Repo rules:**
  - English, short comments.
  - No results committed.
  - No pricing rationale.
- **Tests:**
  - Command: `/home/ubuntu/Catalyst-speed/.venv/bin/python -m pytest <files> -q -p no:cacheprovider` (at most `-n 2`).
  - The harness client installed in that venv is older than the pinned one. Import `play`/renderers from the pinned client when available, and otherwise test the runner with fakes (fake renderer, fake EpisodeClient). Never add harness/env packages to the miner.

## Rulings carried in (designer, 2026-12-18)

- **The orchestrator runs inside the base market process** as a job source (not a separate process): it shares the board, the ledger and the audit coordinator with no IPC. The sandbox key is already on that host. Cost if wrong: one process doing more; it can be split later behind the same source interface.
- **Proof of tokens and resume after proven tokens are deferred** (design "Deferred"). Turn jobs are short, and the 60 s silence rule re-queues a dead miner.

## Review Focus

- **Affinity window:** a later turn is not leased to another miner inside the window, then is leased to anyone after it, with full input paid. Test `test_affinity_reserves_then_releases` (Task 2).
- **Episode with one dishonest turn:** the episode fails, only that turn's miner is struck, the other turns are paid, and the slot re-runs. Test `test_failed_span_strikes_its_miner_pays_the_others_and_reruns` (Task 5).
- **Session cap reached:** no new episode starts, and episodes in progress finish. Test `test_session_cap_holds_new_episodes` (Task 4).
- **Context overflow mid-episode:** the episode ends with stop `context_length` and is graded, as the harness does today. Test `test_overlong_prompt_ends_episode` (Task 3).
- **Market restart mid-episode:** the episode's live state cannot be resumed (the sandbox session is gone). The slot is released, re-run as a fresh episode, and nothing delivered is double-paid. Test `test_restart_mid_episode_reruns_slot_without_double_pay` (Task 4).

---

### Task 1: Shared episode runner

**Files:**
- Create: `reliquary/agentic/__init__.py`, `reliquary/agentic/runner.py`
- Modify: `reliquary/miner/harness_episode.py` (its `HarnessEpisodeRunner` becomes a thin wrapper over the shared runner, with the miner's `generate`)
- Test: `tests/unit/test_agentic_runner.py`, plus the existing `tests/unit/test_*harness_episode*.py`

**Interfaces:**
- Produces:
  - **`agentic.runner.EpisodeRunner(*, renderer_factory, episode_client, max_turns, wall_margin_s=60.0)`.**
  - **`async run(*, token: str, prompt: str | None, generate: Callable[[list[int], int | None], Awaitable[Turn]], on_trace=None) -> EpisodeResult`.** It does what `HarnessEpisodeRunner.run` does today:
    - open the episode;
    - check the tools version;
    - build the renderer and router;
    - run `play` under the wall-clock limit;
    - finish, then read the transcript.

    Only `generate` is injected.
  - **`EpisodeResult(episode_id, trace, final, state, transcript, refusals, error, stop, turns)`.**
  - **`turn_from_tokens(renderer, prompt_ids, completion_ids, stop_reason) -> Turn`:** calls parsed with `renderer.tool_calls(completion_ids, prompt_ids)` (as `harness_episode.validator_calls` does), finish reason from the stop reason.
- [ ] **Step 1: Failing tests:**
  - `test_runner_plays_with_injected_generate` (fake renderer and episode client; two turns, then no calls → `agent_completed`).
  - `test_turn_from_tokens_parses_calls`.
  - `test_miner_wrapper_unchanged` (the existing harness_episode tests pass unchanged).
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement** by moving code, not copying it. **Step 4: Run** — PASS, plus the existing harness/miner tests.
- [ ] **Step 5: Commit** `refactor(agentic): the episode runner takes its generate, shared by miner and orchestrator`.

### Task 2: Turn affinity on the market

**Files:**
- Modify: `reliquary/base_market/schedule.py` (`Scheduler` skips reserved jobs for other miners), `reliquary/tinker_market/jobs.py` (helper `reserved_for(job, now, silent) -> str | None`)
- Test: `tests/unit/test_base_market_schedule.py`

**Interfaces:**
- Produces:
  - `AFFINITY_S = 10.0` in `schedule.py`.
  - `Scheduler(..., affinity_s=AFFINITY_S, silent: Callable[[str], bool] = lambda m: False)`. A job with `prev_miner` and `now - created < affinity_s` is offered only to `prev_miner`, unless `silent(prev_miner)` is true.
  - `BaseMarket` passes `silent` from the board's contact book (phase 1: miner silent 60 s).
- [ ] **Step 1: Failing tests:**
  - `test_affinity_reserves_then_releases`.
  - `test_affinity_released_early_when_prev_miner_silent`.
  - `test_jobs_without_prev_miner_unaffected`.
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement.** **Step 4: Run** — PASS, plus `tests/unit/test_base_market_*.py`.
- [ ] **Step 5: Commit** `feat(base_market): turn affinity, a later turn waits for its miner a short while`.

### Task 3: Market-backed generate

**Files:**
- Create: `reliquary/base_market/turns.py`
- Modify: `reliquary/base_market/runtime.py` (an awaitable source-job API: submit a job for an order and await its result or failure)
- Test: `tests/unit/test_base_market_turns.py`

**Interfaces:**
- Consumes: Task 1 `turn_from_tokens`; phase 2 `order_nonce`, `SampleJob.draw`, `draw_offset`, `rollout_start`.
- Produces:
  - **`BaseMarket.submit_and_wait(order_id: str, job: SampleJob, timeout_s: float) -> JobResult | str`:** the board result, or the failure reason. It uses the board's result waiters.
  - **`turns.MarketGenerate(market, *, order_id, renderer, episode_id, prompt_index, slot, nonce, draw: dict, max_tokens_per_turn, max_total_tokens, adapter, timeout_s)`:** a callable `(prompt_ids, bridged_from) -> Turn` with the job fields of Global Constraints. It records per turn `(job_id, miner, prompt_len, completion_len, draw_offset)` in `.turns`.
    - A turn whose prompt exceeds the base's context or the episode's total raises the harness `OverlongPrompt`.
    - A failed job (all attempts spent) raises `TurnFailed`, and the episode ends with an error.
- [ ] **Step 1: Failing tests:**
  - `test_first_turn_is_elastic_later_turns_pressed_with_prev_miner`.
  - `test_draw_offset_counts_previous_completions`.
  - `test_overlong_prompt_ends_episode`.
  - `test_failed_job_raises_turn_failed`.
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement.** **Step 4: Run** — PASS.
- [ ] **Step 5: Commit** `feat(base_market): a market-backed generate, each turn a job`.

### Task 4: The orchestrator source

**Files:**
- Create: `reliquary/base_market/episodes.py`
- Modify:
  - `reliquary/base_market/runtime.py` (attach agentic order tasks: an `episode` manifest with `market` set);
  - `reliquary/base_market/__main__.py` (build the session opener and the episode client);
  - `reliquary/sandbox/sessions.py` (an `orchestrator` engagement kind with its own policy limits from the env);
  - `reliquary/admin/service.py` (agentic eval orders may target a base market: the `episode` path accepts `base_market` like phase 2 Task 4, and the manifest's `market` block carries the adapter and deadline; no prompt_ids artifact, since record 0 carries the task).
- Test: `tests/unit/test_base_market_episodes.py`, `tests/unit/test_sandbox_orchestrator_policy.py`

**Interfaces:**
- Consumes: Tasks 1-3; phase 2 `OrderSource` patterns (slots, attempts, snapshot, records).
- Produces:
  - **`episodes.EpisodeSource(job, *, market, open_session, runner_factory, records, clock, max_live)`:**
    - Each upkeep tops up running episodes (asyncio tasks) to `min(max_live, per-order cap, free sessions)`, only while the market's pressed queue is under one batch of `fleet_units_s` (phase 1 signals).
    - Each episode: open a session (orchestrator kind), run `EpisodeRunner.run(generate=MarketGenerate(...))`, then write the trajectory submission record in today's shape (`corpus/trajectory.py build_trajectory` fields: tokens, `turns[start, end]`, final diff, stop, transcript).
    - Each turn span carries `market: {job_id, miner, nonce, draw, draw_offset, adapter_sha256}`.
    - It hands the episode to the audit coordinator (Task 5).
    - On restart, slots whose episode was running are released and re-run; turn jobs already delivered stay paid only through their verdict (no double pay).
  - **`sessions.SandboxPolicy` for `orchestrator`:** `max_live` = `RELIQUARY_ORCHESTRATOR_MAX_LIVE` (default 96), per-order = `RELIQUARY_ORCHESTRATOR_MAX_PER_ORDER` (default 32); no per-hour or aborted-per-day limit.
  - Signals: `GET /rl/market` adds `episodes_live`, `episodes_cap`.
- [ ] **Step 1: Failing tests** (fake session opener, fake runner, fake market):
  - `test_episode_played_and_trajectory_record_written`.
  - `test_session_cap_holds_new_episodes`.
  - `test_new_episodes_wait_while_pressed_queue_is_long`.
  - `test_restart_mid_episode_reruns_slot_without_double_pay`.
  - `test_orchestrator_policy_ignores_miner_limits`.
  - `test_admin_agentic_order_on_base_market`.
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement.** **Step 4: Run** — PASS, plus `tests/unit/test_base_market_*.py`, `tests/unit/test_admin*.py`, `tests/unit/test_sandbox*.py`.
- [ ] **Step 5: Commit** `feat(base_market): the orchestrator plays agentic orders, each turn a market job`.

### Task 5: Audit per episode

**Files:**
- Modify:
  - `reliquary/base_market/audit.py`: episode items with per-turn spans. Verdict per span: pay the passed turns, strike the failing turn's miner, re-run the slot.
  - `reliquary/validator/corpus_audit_protocol.py`: `AuditItem.span_draws: list[dict] | None`, one DrawSpec wire per span, additive.
  - `reliquary/validator/corpus_audit_executor.py`: score each span with its draw and, on a replay base, the routing of its turn.
- Test: `tests/unit/test_base_market_audit.py`, `tests/unit/test_corpus_audit_executor_adapters.py`

**Interfaces:**
- Consumes: Task 4 episode records and spans; phase 2 coordinator; executor.
- Produces:
  - **`AuditCoordinator.deliver_episode(order_id, sid, item)`:** the item holds the final tokens, the spans `[(start, end, draw_wire, miner, board_job)]` and the adapter.
  - **Executor:** per-span draw diagnostics returned in order (`ItemScore.span_draws`, additive).
  - **Coordinator:**
    - judges each span (replay floor on a replay base);
    - writes one verdict document for the episode submission (`passed` = all spans passed);
    - pays each passed span's turn job (ledger rows by board job id);
    - strikes the failing span's miner;
    - calls the source's `on_verdict(sid, passed)`.
  - Long episodes over the executor's 60k-token window are split per turn group into several items, all of which must pass.
- [ ] **Step 1: Failing tests:**
  - `test_episode_spans_judged_each_with_its_draw`.
  - `test_failed_span_strikes_its_miner_pays_the_others_and_reruns`.
  - `test_long_episode_split_into_items`.
  - `test_executor_returns_span_draws`.
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement.** **Step 4: Run** — PASS, plus `tests/unit/test_corpus_audit*.py`, `tests/unit/test_base_market_*.py`.
- [ ] **Step 5: Commit** `feat(base_market): one audit per episode, each turn judged with its own draw and miner`.

### Task 6: End-to-end and runbook

**Files:**
- Create: `tests/unit/test_base_market_phase3_e2e.py`, `docs/runbooks/base-market-agentic.md`

**End-to-end test:**
- [ ] **Step 1: Write the test.**
  1. An agentic eval order (2 tasks × n = 1) on the base market, with a fake EpisodeClient (record 0, tools, a scripted box that answers calls and grades) and a fake renderer.
  2. Two fake miners serve turn jobs. The affinity keeps turns on one miner; one turn is served by the other miner after the first goes silent.
  3. A fake executor fails one span of one episode; the episode re-runs and passes.
  4. Assert:
     - the eval is final;
     - `SignedEpisodeGrader`-compatible records exist;
     - pay documents carry each turn's miner and price;
     - the struck miner is the failing span's.
- [ ] **Step 2: Run** — fix wiring only until PASS.
- [ ] **Step 3: Runbook.** Cover:
  - the orchestrator key and policy env;
  - which agentic sets are served;
  - the GPU and sandbox gate procedure (SWE and Terminal-Bench episodes end to end on a Qwen4 base market; user go required).
- [ ] **Step 4: Run** the slice `tests/unit/test_base_market_*.py tests/unit/test_agentic_*.py tests/unit/test_corpus_audit*.py tests/unit/test_admin*.py tests/unit/test_sandbox*.py` — PASS.
- [ ] **Step 5: Commit** `test(base_market): agentic episodes end to end; runbook`.

## Out of this plan

- Proof of tokens on request and resume after proven tokens.
- Agentic RL.
- The GPU and sandbox gate run (needs the user's go).
- Retiring the miner-side agentic path (phase 4).
