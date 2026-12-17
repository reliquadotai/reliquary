# Tinker mode: Tinker-compatible LoRA training, sampled by the miner market

Status: draft 2026-12-08, not approved. Replaces the 2026-12-07 draft (verification before delivery, no substitution,
fallback sampling on the gateway). Step 1 (the Miles gateway serves tinker SDK 0.42 / tinker-cookbook 0.8) is PR #706,
merged.

## 1. Product

Two modes for the customer:

- **Hosted training** (exists): we run the loop, the environments and the grading; full fine-tuning; miners sample.
- **Tinker mode** (this doc): the customer runs the loop, environments and rewards on their machine with the official
  `tinker` SDK and cookbook, pointed at our `base_url`. We train a LoRA; miners sample.

Logic kept from hosted training: miners generate the data, the trainer trains and verifies in the same forward,
everything runs asynchronously, and the trainer is always full.

Decided (user, 2026-12-07/08):

- fully Tinker-compatible API, including custom losses (`forward_backward_custom`);
- LoRA, on a trainer shared between customers; Qwen3-8B first;
- miners serve several customers' adapters and other tasks on the same base in the same batch;
- forced Gumbel draw and substitution, as in hosted training;
- every run is public: the miner who samples holds the customer's adapter. No private tier at launch;
- only `match_floor` is exposed; lag stays internal;
- billing: verified tokens at the market price, plus trainer time per use.

## 2. API

| Call | Where | What changes vs Tinker |
|---|---|---|
| `create_lora_training_client` | shared trainer | a slot on a shared multi-LoRA trainer |
| `save_weights_for_sampler` | trainer -> R2 | adapter exported, ref (sha256, URL) published to the market |
| `sample` | miners | forced Gumbel draw; each sequence registered in the session's sample registry; returned logprobs are the miner's, indicative only |
| `forward_backward` (built-in losses) | trainer | the same forward verifies registered spans, substitutes v*, masks rejected rows; on-policy on drawn positions (below); verdicts returned |
| `forward_backward_custom` | trainer + customer | its final `cross_entropy` pass verifies the drawn spans and drops rejected rows (no substitution: the weights are the customer's gradient on those tokens) |
| `optim_step`, `save_state`, `load_state` | trainer | unchanged |

### Recognising miner samples without changing the customer's code

The cookbook builds its `Datum`s itself (prompt tokens + sampled tokens, several turns for multi-turn envs) and
passes no sample id. The gateway finds the samples by content:

- `sample` registers each returned sequence under `(len(prompt), H(prompt ids))`, with its completion ids, nonce
  and the export it was drawn for;
- `forward_backward` computes the prefix hashes of each datum's tokens (one rolling pass), looks up every prefix
  length in the registry, and keeps a hit when the datum's next tokens equal the registered completion (a completion
  may end before the datum does: multi-turn, observations follow);
- matched spans are drawn positions for the verification (keys from the nonce, in draw order); everything else in
  the datum (prompt, observations, the customer's own tokens) is trained as given;
- a span that diverges from its registered completion (the customer edited the tokens) is not a match: trained as
  given, not paid.

So rows the customer brings (SFT, DPO, tokens sampled elsewhere) are trained without verification and no miner is
paid for them. Registry entries live for the session (TTL), in the gateway's memory, bounded per customer.

### Built-in losses on drawn positions: on-policy, as in hosted training

On every position a miner drew, the old (sampling) logprob is the training forward's own, detached: the importance
ratio is 1, exactly as in the hosted substitution loss. A miner's reported logprobs never reach the loss.

This is not an approximation. The trainer redraws each position with the current weights and the job's Gumbel keys
(v* = argmax(logits/T + g)): a matching token is the one the policy being trained draws under that noise, a
mismatch within the gap tolerance is replaced by v*, beyond it the row is masked. Either way the trained token is a
draw of the current policy, so pi_theta / pi_old = 1 by construction: there is nothing to correct and nothing to
clip. Staleness (async sampling with an older export) is bounded by the hosted rules (gap tolerance, final-EOS gap,
`match_floor`), not by the ratio.

What this means for the customer, on market samples:

- whatever the `loss_fn` and its config, the update is advantage x grad log pi: PPO/CISPO clipping and the
  customer's `sampling_logprobs` have no effect there;
- several optimizer steps on the same batch redraw v* with the new weights at each `forward_backward`: not a
  replay with importance correction;
- the advantage computed on the miner's sequence applies to v* where a token was substituted (0.4-0.8 % of
  positions in T18);
- sampling: temperature > 0 and stop token ids only (no top_p/top_k/min_p, no greedy, no prompt logprobs, no
  string stops).

The customer's own rows (SFT, DPO, tokens sampled elsewhere) keep full Tinker semantics: ratio, clipping and
corrections apply as given. Off-policy research belongs there.

Each verified datum returns, in `loss_fn_outputs`, what it trained on: `drawn` (1 on a miner's draw, 0 on the
customer's own tokens), `vstar` (the trained target), `match` (0 on a substituted position), `gap`, and `gate`
(admitted, stochastic and drawn tallies, max gap, final gap, substitutions).

## 3. Flow

```
customer                       trainer (shared, multi-LoRA)          market                     miners (multi-LoRA vLLM)
--------                       ----------------------------          ------                     ------------------------
save_weights_for_sampler  ->   export adapter -> R2, ref       ->    tinker:<base> jobs
sample(prompt, n)         ->                                   ->    lease (nonce = H(secret,  -> base + adapter (LRU),
                                                                     job))                        forced Gumbel draw
                          <-   tokens, logprobs, sample_id     <-    submission (registry)     <-
grade locally, build Datums
forward_backward(datums)  ->   queue (fair, all customers)
                               forward: fp32 head, picks for the
                               nonce, match / gap / EOS gap;
                               substitute v* (gap <= 3, trained
                               with the original reward), mask
                               rows over 8; loss; backward
                          <-   loss outputs + verdicts          ->   pay verified tokens
optim_step                ->   step on this customer's adapter
```

- One lease = one `sample` call (the n sequences of a prompt), one miner, one draw.
- A sampler path names one immutable export, so a miner holds it or downloads it: no lag on `sample`. With
  `kind="inflight"`, a miner may sample with an export up to `lag_target` behind, verified against the one it declared.
- A re-lease reuses the nonce: a refused job costs latency, never biases which samples the customer sees.

### Where it runs: a hosted order's path

A Tinker order is a hosted training order with `mode: "tinker"`; every piece of the hosted path is reused.

| Step | Hosted order | Tinker order |
|---|---|---|
| Create | `POST /admin/v1/training` | `POST /admin/v1/training/tinker`: same replay digest, USD-per-Mtoken price turned into the ceiling, payout rail, cap guard |
| Registry | entry with `training_order` | a `corpus-generation`, `period-ema-v1` entry, job id `<prefix>tinker-<id>`, contract `reliquary/tinker-market/v1` (base model, revision, LoRA rank, eos); the corpus control screens it out |
| Controller | `rl supervise` runs `reliquary validate` | the same supervisor runs the market (`python -m reliquary.tinker_market serve`) on the task's loopback port, behind the same RL front |
| GPU pod | trainer-miles image, `reliquary train-async` | same image, `python -m reliquary.tinker_market gateway` (the LoRA gateway), same variables plus its public URL and the customer's API key digests |
| Pod auth | trainer executor token (TLS, heartbeat, revocation) | same |
| Bill | `rl/<task>/spend.json`, `final` rule | same file and schema, from the corpus settler |
| Stop | retired, deadline, token limit | same; the supervisor stops the market once its bill is final |

The gateway serves only the API keys whose sha256 the platform gives it (`RELIQUARY_TINKER_API_KEY_SHA256S`); any
other key gets 403. v1 runs one gateway per order; sharing one gateway between customers is a later optimisation,
invisible to them.

Miners run `reliquary mine-tinker --base-model Qwen/Qwen3-8B`: the validator is discovered as for `mine-async`, the
markets are found in `GET /rl/tasks` (a market's view: `kind: tinker`, base model, open, price ceiling), and one vLLM
engine leases from every open market of its base model, best paid first, in the same batches.

## 4. Verification and pay (same rules as hosted training)

- The verification is the training forward: no extra GPU pass for built-in losses.
- Gap per mismatch <= `RL_SUBSTITUTE_GAP` (3): v* substituted, trained with the original reward, miner paid.
- 3 < gap <= `RL_GAP_TOLERANCE` (8): substituted, trained, not paid.
- Gap > 8, final-EOS gap > 1, or match below `match_floor`: row masked (zero loss weight), not paid; miner strike as
  in hosted.
- Grading before verification is the same as in hosted training (re-grade after the step). Prod substitution rate:
  0.64 % of positions.
- A sample never used in `forward_backward` is not paid (no verdict, no pay): the cookbook drops groups whose
  rewards are all equal, so honest miners lose samples at the customers' drop rate whatever they do, and the
  `tinker:<base>` price carries it. No extra GPU audit.
- Pay is the corpus pay path, as for an order's generation task: paid samples become the job's verdict documents
  in the corpus record store (one per miner and verdict batch: hotkey, tokens, received_at), and
  `CorpusPeriodSettler` pays each closed period min(cap, max price x verified tokens) into the task's period
  archive. The market only adds what it alone knows (`reliquary/tinker_market/ledger.py`): who delivered each
  sequence and its length (a verdict is credited to the deliverer, never to the miner it names), the first verdict
  per sample (paid once), and an outbox to the record store.
- Strikes: a refused sample is unpaid, not a strike. A hotkey with more than half of its last 50 verdicts refused
  (20 at least) takes one confirmed failure on the job's miners document (`audit_policy`): suspect, banned after
  `ban_after_failures`, unpaid work forfeited. Honest refusals (stale async samples) run near 2 %.
- Admission: hotkeys registered on the subnet (the RL lease routes' snapshot) and not banned (`ban_check`).

`match_floor`: per sampling client, default 0.90, range [0.80, 0.99]. Rollouts with fewer than 20 drawn positions are
judged by the gap tests only.

## 5. Cost: the trainer is always full

- **Shared trainer:** N LoRA slots on one base model. Tinker calls are futures; the queue mixes operations of all
  customers, so while one waits for samples or computes a custom loss, another trains. Packing several customers'
  rows in one forward/backward (multi-LoRA batch) is the target; per-customer micro-batches are the fallback.
- **Custom loss:** `forward_backward_custom` needs a forward, a round trip to the customer, then a backward. About
  1.5x a built-in loss, as at Tinker; billed accordingly.
- **Miners:** one base model in memory, many adapters in an LRU, mixed in one vLLM batch with requests on the bare
  base (batch/eval orders on that base). A miner of `tinker:Qwen3-8B` sells to every customer and order on Qwen3-8B.
  Hosted training (full fine-tuning) cannot share them: its weights diverge from the base after one step.
- **Scaling:** trainer pods added on queue wait, removed when idle; adapters evicted to R2.

## 6. Billing

As a hosted order: the miners' spend (`spend.json`, alpha x `usd_per_alpha`) plus the gateway pod's GPU time.

- Sampling: verified tokens at the order's price ceiling (auction pricing, as hosted).
- Training: tokens processed by `forward_backward` (x1.5 for custom), plus `optim_step`, priced per model size.
- Storage: saved states and exports past a free quota. Checkpoint download included.

## 7. Risks and open questions

Step 0 measured (T17, 8xH200, Qwen3-8B, rank 32, 2026-12-09): the Miles gateway mixes several customers' rows in
one training batch and merges their `optim_step` (37.1k tok/s for 1 client, 34.4k aggregated for 4 on TP1xDP4); the
export is a standard PEFT adapter (177 MB, 0.3 s, includes an `lm_head` LoRA); vLLM 0.29 loses 21 % throughput with
one adapter and 36 % with 32 mixed ones (cold load 0.25 s); vLLM LoRA vs trainer logprob gap 0.0103 mean (base vs
base: 0.0086); the cookbook 0.8 async recipe runs against the gateway.

End to end measured (T18, 2xH100, Qwen3-8B, rank 32, 2026-12-09): one market, one miner, the LoRA gateway, the
cookbook. Smoke: 100 % match at T=1, 99.6 % at T=0.7. Sync cookbook: 99.6 % match, 0 rows rejected, 100 % paid.
Async, 2 customers: 99.2 % match, 7 honest rows rejected (the floor on stale samples, about 1.7 %, as hosted
training's lag rejects). `sample` latency through a lease: 0.28 s (1 x 32 tokens), 2.11 s (4 x 256). Adapter tar:
185 MB. Miner logprobs vs trainer: 0.011 mean, 0.06 max per sequence (vLLM `raw_logprobs` are T=1 logprobs). The
gateway OOMs at 16384 tokens/GPU on 80 GB: LoRA mode defaults to 8192, full recompute, expandable segments.

1. **`sample` latency**: 0.3-2.1 s through a lease (T18); to re-measure with remote miners and cold adapters.
2. **Miner cost of LoRA**: -21 % to -36 % throughput; the `tinker:<base>` price per token must carry it.
3. **Forced-draw match rate under LoRA**: confirmed (T18, 99.2-100 %).
4. **`lm_head` LoRA**: the fp32-head verification must include it; check vLLM 0.30 (miners) loads it.
5. **Sharing fills idle time, it does not add throughput**: one customer with large batches already fills the
   trainer; sharing pays while customers wait for samples or compute custom losses.
6. **`stable_reinforce`** needs `record_stability_info`, undocumented: refused with a clear message for now.
7. **Adapter exposure**: decided, every run public.
8. **Next base models** after Qwen3-8B (Qwen3.5-9B is the cookbook 0.8 default).

## 8. Plan (estimates)

Order: each increment runs end to end before the next.

- **A. Shared LoRA trainer** (Miles `--mode lora`, SGLang sampling on the pod, as T17): the Tinker API works, for us
  only (internal key). Base for the rest.
- **B. Verification in `forward_backward`**: registry + content matching + gate composed with the built-in losses,
  with samples still from the pod's SGLang under the forced draw (all should match): tests the verification alone.
- **C. `sample` on miners**: `tinker:<base>` jobs, multi-LoRA miner, pay. SGLang on the pod removed.
- **D. Platform**: customer keys, isolation between sessions, per-use billing, hosted/Tinker choice.


| # | Piece | Where | Days |
|---|---|---|---|
| 0 | GPU measurements (done, T17, 9.31 $) | lab | - |
| 1 | Shared trainer: LoRA mode in `gateway_command`, fair queue, R2 eviction | fork + Catalyst | 2-3 |
| 2 | Sample registry + in-forward verification, substitution, masking, verdicts | fork + Catalyst | 3-4 |
| 3 | `tinker:<base>` task: jobs, leases, same-nonce re-lease, pay per verified token, spot checks | Catalyst controller | 3 |
| 4 | Miner: multi-LoRA vLLM, adapter LRU, forced draw per request | Catalyst miner | 2-3 |
| 5 | Adapter export -> R2, `inflight` lag | fork + Catalyst | 1-2 |
| 6 | Platform: keys, sessions, per-use billing, checkpoint download, hosted/Tinker choice | platform | 3-4 |
| 7 | Trainer autoscaling on queue wait | platform + Catalyst | 2 |
| 8 | End-to-end: cookbook rl_loop (sync and async), 2 customers, local miners | lab | 1-2 |

About 3.5-4 weeks.

Status (2026-12-10, branches `feat/tinker-market` and the fork's `feat/tinker-mode-verify`, not pushed): 1-5 and the
hosted-path integration are written and unit-tested; 8 ran in the lab (T18). Left: the trainer-miles image with the
fork branch, the platform side of 6 (pod rental for Tinker orders, customer keys and their digests, billing), and a
GPU run of a real order through the admin, the supervisor and the front.
