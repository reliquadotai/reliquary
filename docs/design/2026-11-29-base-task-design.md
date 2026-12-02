# Base task and the fixed 10 % share — design

Status: design, not built. Builds on `feat/order-contracts` (contract pricing, per-coldkey standing and audit share
`q_i`). Ships with grizz's J+2 payment branch, like the contracts branch, but the 10 % itself is paid by the weights.

## 1. Intent

A fixed 10 % of the miners' emission is paid every epoch to every miner in proportion to its real share of the
work done on the subnet. For that share to exist when no customer order runs, the subnet always offers a base task:
a permanent order that generates distillation data on a fixed open model. Customer orders always pay more than the
base task (their own price plus the same 10 % share), so miners leave the base task as soon as a customer needs them.

Why: keep GPUs busy and UIDs alive (a UID with no incentive is deregistered), make every participant visible
on-chain, and turn idle capacity into a dataset we own. What we do with the dataset is decided later; the first
month of prompts (section 5) buys that time.

## 2. Goals, non-goals, anti-goals

Goals
- The 10 % share is paid every epoch, split by validated, model-weighted output tokens across all tasks.
- A base task is always available, open to any miner with a Hopper card, validated by the existing forced-draw audit.
- A miner can drop the base task instantly, at no cost, when a customer order wants it.
- The data is useful: general distillation traces from the strongest open model that fits one card.

Non-goals (V1)
- No Pearl mining (no Pearl variant of the chosen teacher) and no Dolphin or other external network.
- No continuous prompt generation; V1 runs on a curated stock of about 5.5M prompts (section 5). Generating
  prompts with the network is the next step.
- No decision on the dataset's final use (own model, sale, publication).
- No change to customer pricing or to the contract system's rules, except the priority hook in section 7.

Anti-goals
- The base task must never pull a card away from a customer order that needs it.
- No exchange rate between unlike units (hash shares, GPU hours); everything is counted in tokens.
- No volume that a miner can inflate: the prompt is fixed by the lease and the output by the forced draw.

## 3. Approaches considered

1. **Pure Pearl mining as the idle task** (pool, worker name = hotkey). Real revenue (about 20–25 % of an H100's
   rental) but useless work, a second unit (shares) next to tokens, and trust in pool statistics. Rejected.
2. **Inference on a Pearl model, mining inside our generation.** One unit (tokens) plus PRL revenue, but forced
   8-bit Pearl kernels, eager mode, no miner optimisation, and only four Pearl models exist (none is a top teacher
   that fits one card). Rejected for V1; may come back if a Pearl variant of a strong one-card model appears.
3. **Dolphin network.** Real-time serving driven by its own demand (not always available), closed obfuscated
   binary, its own models and verification we cannot audit. Rejected.
4. **Large teacher (Inkling 2 Small, 594B/17B active; Inkling-Small 276B).** Best data, but 2–4 H200 per
   replica: the 10 % share (about $390/day at the 10-01 emission and a $212 TAO, to recheck on-chain) pays one or
   two nodes, our audit card costs as much as a node, and most miners cannot run it. Rejected for the permanent task.
5. **Chosen: general distillation on the best one-card open model**, as an ordinary platform order with a `base`
   pricing mode. Most miners can join, one audit card suffices, the teacher is a parameter we can swap later.

## 4. Teacher

- **Qwen3.8-27B, FP8** (official checkpoint, about 28 GB, about 45 GB free for KV cache on an H100; vLLM stable;
  Apache 2.0, no restriction on training other models with its outputs). Artificial Analysis Intelligence Index
  v5.0.2: 20 at xhigh effort, tied first among one-card open models. Three effort levels (low, medium, xhigh).
- Hybrid DeltaNet/attention, the Qwen3.5 family we already audit in production. Must be checked: bit-exact forced
  draw replay when batch size varies (section 12).
- Fallback: **Nanbeige4.3-33B, FP8** (plain Llama architecture, simplest determinism; English and Chinese only;
  KV cache about 3x Qwen's).
- Precision is fixed for everyone, including the audit card: FP8, so Hopper cards only (H100, H200). BF16 would
  admit A100 80 GB but leaves little KV cache on an H100.
- The teacher is a field of the base order: replacing it is a new base order, nothing else changes.

## 5. Prompts (V1 stock)

About 5.5M unique prompts, about 47 % verifiable:

| Domain | Share | Sources | Verifiable |
|---|---|---|---|
| General chat | 30 % | WildChat-4.8M (first turn, ODC-BY), Nemotron v2 chat | no |
| Maths | 25 % | NuminaMath-1.5, OpenMathReasoning, Nemotron-Math-v2 | yes (answer) |
| Multilingual | 13 % | Aya (native), Nemotron v2 multilingual | no |
| Code | 12 % | rStar-Coder, OpenCodeReasoning / Nemotron-CP, TACO / CodeContests (train) | yes (tests) |
| Science | 10 % | WebInstruct-verified, Nemotron-Science | yes (answer) |
| Instruction following | 6 % | Nemotron-IF-Chat | partly |
| Tool use | 4 % | Nemotron v1 tool_calling, ToolACE | partly |

- Excluded: non-commercial licences (MegaScience, SCP-116K, APIGen-MT), xLAM-60k ("research only"),
  LMSYS-Chat-1M (no redistribution, and miners see prompts), Tulu 3 non-commercial subsets, the lmsys-derived part
  of Nemotron v1 chat.
- Before launch: 13-gram decontamination against our eval sets (drop NuminaMath amc_aime/olympiads_ref,
  CodeContests/Codeforces test splits), MinHash dedup across sources, PII and secret filter on WildChat.
- Each prompt carries its domain, source, licence and, when it has one, its reference answer or tests (kept
  validator-side, never sent to miners).
- Prompts are published to miners as ids, like current orders.
- Duration: about 10k generated tokens per prompt on average (medium effort, 4 samples on verifiable prompts) and
  1–3B tokens/day of base capacity give 3–8 weeks. When the stock runs low, the next stock is produced in another
  round (more curated sources, or prompts generated by the network from web documents, personas and procedural
  generators); that is a separate design.

## 6. The base order

- An ordinary platform order on the Reliquary account, pricing mode `base` (registry `pricing`, next to
  `auction` and `contract`). One base order at a time.
- Permanent: no end date, no customer, no quote, no deadline. It ends only when its prompt stock is exhausted or we
  retire it.
- No price of its own: its tokens are paid only through the 10 % share (section 8).
- Generation: single turn, Qwen3.8 chat template, thinking effort medium, `max_new_tokens` 16,384, Qwen's
  recommended sampling (temperature 0.6, top_p 0.95), forced draw seeded per (prompt, sample).
- Samples per prompt: 1 on non-verifiable domains, 4 on verifiable ones (so the dataset can keep correct answers).
- A truncated answer (hit the cap) is a valid record and its tokens count; it is flagged for the dataset filter.

## 7. Leases and priority

- Existing draw leases (`draw_leases.py`). Lease time = 300 s + 16,384 / 10 tok/s, about 30 min.
- **Dropping a base lease is free**: no lapse charge, no halving of the hotkey's lease allowance for leases that
  expired unused, no reliability effect. The slot returns when the lease expires. A miner can also hand a lease back
  explicitly (route to add if none exists) so the slot returns at once.
- Per-hotkey limits: the usual concurrency cap (`MAX_LEASES_PER_HOTKEY`); the per-job share cap does not bind on a
  job this large. New coldkeys keep the existing 16-slot cap so their q = 1 audits stay bounded.
- **Priority** (builder's call, confirm): base leases count against the hotkey's declared capacity (the
  contracts branch's per-hotkey capacity, R6). A hotkey may hold base leases only on capacity left after its live
  contracted slots. Any hotkey of a coldkey that has a live contract delivering under its contracted rate (the
  contracts branch's rate check) is refused base leases (`contracted_elsewhere`), so a coldkey cannot keep a
  contract on one hotkey and point the same GPUs at base work on another. Idle contracts that gave their
  reservation back may take base leases. Base leases never count as a contract's deliveries.
- **Pacing** (builder's call, confirm): the base order's live leases are paced on its audit capacity (the
  contracts branch's `MarketPace` for the base market), so the audit queue stays bounded. When base leases are
  scarce they are shared equally per coldkey, then first come within a coldkey.
- The base order never takes part in contract windows, top-ups, waitlists or exits.
- Reference miners rank the base order last and start it only when no customer order is reachable; on winning a
  contract they stop taking base leases and let the open ones lapse.

## 8. The fixed 10 % share

> **Ruling R34 (2026-11-30) supersedes the checkpoint weighting for V1.** The 10 % is split by plain output tokens
> (each archive's `tokens_by_hotkey`), every model alike, with no weight table, no bench and no fallback. A per-model
> rule comes later. The weighting bullets below describe that later rule, not V1.

- Every epoch, 10 % of the miners' emission is split across hotkeys in proportion to their validated weighted
  output tokens in that epoch, over all tasks (customer orders, RL, base task).
- Weighted token = output tokens × the weight of the job's checkpoint (the checkpoint a job pins fixes its
  precision, so no separate precision key). Weight = measured H100-seconds per output token of that checkpoint on a
  fixed bench (vLLM, saturating batch, representative lengths) ÷ the same for Qwen3.8-27B FP8 (= 1.0), rounded to
  0.05. A checkpoint not yet measured gets the formula fallback (active parameters ÷ 27e9, rounded to 0.05) until it
  is. Table in the registry, published, versioned; re-measured only when a checkpoint is added. Agentic and RL
  tokens use their checkpoint's weight (a per-task-type factor is left for later).
- Counted tokens: output tokens of records that passed their audit or were not drawn for audit. Records forfeited
  by a failed audit, voided by a ban, or duplicates do not count. Prompt tokens do not count.
- Correct and wrong answers count the same: under the forced draw the miner does not choose the output.
- A record's tokens count in the period its audit hold ends (the existing hold, 1800 s), so records voided by a
  failure found during the hold never reach the split. A failure found after the hold voids the records as today;
  the 10 % already paid on them is not taken back (same loss as order pay today) (builder's call).
- RL (builder's call): no RL run is live, so V1 counts customer orders and the base task. RL tokens join the
  split when RL relaunches, counted as the matched tokens its window archives already pay for.
- Standing (builder's call): base work counts toward a coldkey's clean audited tokens behind `q_i` (it earns trust
  honestly, at q = 1 meanwhile), but not toward reliability `r`, the delivered volume behind `cap_i`, or `held_i`:
  nothing is committed on the base task.
- **Paid directly by the weights** (decided): each epoch's 10 % is split by the tokens whose hold ended in that
  epoch and added to each hotkey's weight next to its order earnings. It does not go through grizz's J+2 ledger.
- **The 10 % never shrinks** (decided): it is a fixed reserve the global clamp never touches. All customer and
  internal orders together are capped at the other 90 %; the existing global scale-down applies to those 90 % only,
  so registry caps are lowered so that their sum fits in 0.9.
- **Overflow** (decided): when orders would need more than the 90 %, the surplus is paid manually by us out of the
  orders' revenue, outside the weights. The validator records per hotkey what the clamp cut (the manual payout list).
- An epoch with no validated tokens burns its 10 %.
- **With grizz's J+2** (#595 ledger, #597 payer, #598 collector routing): customer orders may move to the
  `collector` payout rail (no weight; paid by `reliquary ledger pay` from the collector at J+2). Their tokens still
  count in the 10 % split, which stays on the weights. That rail is the "overflow paid out of order revenue". The
  unpaid share that #598 routes to the collector becomes 1 − 0.10 − the weight-paid tasks' total. The 10 % term
  changes the weight schedule that #595's reconciliation pins (`_period_weights` + `_replay_ema`), so that test
  moves with it, and period archives must carry per-hotkey output tokens on every rail.
- The rest of the 90 % that orders do not use burns (or goes to grizz's collector routing).
- The split runs with the period archives; each archive records each hotkey's weighted tokens and its 10 % amount.

## 9. Audit

- Forced-draw audit as today, on one dedicated audit card holding the base teacher in the same FP8 checkpoint.
- Per-coldkey audit share `q_i` from the contracts branch: a new coldkey starts at q = 1 and falls towards
  Q_MIN = 2 % as its clean audited tokens grow (Q_T0 = 5M tokens). The base order's own `audit_q` floor is Q_MIN.
- Capacity: replaying a known output is prefill-only, roughly 10–30x faster than generating it; at 2 % one H100
  audit card follows about 20–50 miner cards. A second audit card is added if the audit backlog grows.
- A failed audit: the record is forfeited and the existing operator-level forfeit and ban rules apply.

## 10. Data and storage

- Records (prompt id, sample index, seed, output, token counts, truncation flag) go to R2 like corpus records.
- A validator-side grader marks verifiable records correct or not (maths and science: answer match; code: tests run
  by the existing executors). Grading never changes pay.
- Export: a periodic dataset snapshot (all records, plus a filtered view: correct verifiable answers, non-truncated
  answers, dedup). Its final use is decided later.

## 11. Gaming and failure cases

- Volume inflation: impossible beyond honest generation (prompt fixed by the lease, output by the draw).
- Sybils: the share is per token, so extra hotkeys earn nothing more; new coldkeys pay full audit.
- Lease hoarding to starve others: concurrency cap and lease expiry; the stock is large.
- Staying on the base task instead of a won contract: the no-show and disappearance rules of the contracts branch
  charge it; base leases are refused to contracted hotkeys anyway.
- Our outage (audit card or validator down): base work is not charged to anyone; records wait for audit.

## 12. To measure before launch

1. Qwen3.8-27B FP8 forced-draw replay is exact across batch sizes (else switch to the fallback).
2. Qwen3.8-27B FP8 throughput on one H100 and one H200 at medium effort (sizes the stock's duration and the audit).
3. Current miner emission and alpha price on-chain (sizes the 10 % share).

## 13. Left to the builder

- Exact weight table values, the dataset snapshot format and cadence, the explicit lease hand-back route if none
  exists, where the 10 % split is computed (settlement or weight setter), and the prompt preparation pipeline.
