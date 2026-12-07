# Tinker-compatible RL API: `sample` served by the miner market

Status: draft 2026-12-07, not approved. Step 2 of the Tinker-compatible RL API (step 1: the Miles gateway serves
tinker SDK 0.42 / tinker-cookbook 0.8, PR #706).

## 1. What the customer sees

The customer runs a Tinker loop on their machine (environments, rewards, the loop itself) and points the official
`tinker` SDK at our gateway. `forward_backward`, `optim_step`, `save_*` and `load_*` run on our trainer GPUs (Miles,
Megatron). `sample` runs on the miner market, verified before delivery. Nothing in their code changes except
`base_url`, plus one optional extension: `match_floor` on the sampling client.

Decided (user, 2026-12-07):

- only `match_floor` is exposed; the lag between the weights a miner holds and the ones requested stays internal;
- billing as an RL task: matched tokens at the market price, plus the trainer's GPU-hours;
- LoRA first (several customers share a base model at the miners), Qwen3-8B first;
- every training run is public: the miner who samples holds the customer's sampler weights, by construction. The
  terms say so. No private tier at launch.

## 2. Flow

```
customer                gateway (our trainer pod)               controller / market            miners
--------                -------------------------               -------------------            ------
save_weights_for_sampler -> export LoRA adapter
                          -> upload to R2 (session prefix)  ->  adapter ref (sha256, URL)
sample(prompt, n, params) -> sample job: prompt ids, n,
                             params, adapter ref,
                             nonce = H(secret, job id)      ->  lease to a contracted miner  -> base + adapter
                                                                                                (vLLM multi-LoRA),
                                                                                                forced Gumbel draw
                          <- tokens                         <-  submission                  <-
                          verify: one prefill with the
                          requested weights -> picks, match,
                          gaps, logprobs
                          floor/gap fail -> re-lease, same nonce
<- SampleResponse (tokens, logprobs from the verifier)
```

- **One lease = one `sample` call** (the n samples of one prompt), so a group comes from one miner and one draw.
- **The requested weights are immutable** (a sampler path names one export), so a miner either holds them or
  downloads them: there is no lag on `sample`. The internal lag only appears with `kind="inflight"`, see section 6.
- **A re-lease reuses the nonce.** Another honest miner draws the same tokens, so a refused job costs latency but
  never biases which samples the customer sees (same rule as the eval/batch draw).

## 3. Verification

Every sample is verified before delivery (not an audit share: the customer trains on all of it).

- **Where:** the gateway's rollout GPU, which today runs SGLang to sample, becomes the verifier: a prefill of prompt
  + completion with the requested adapter, fp32 LM head, the Gumbel picks for the job's nonce, then the match rate,
  the Gumbel gap per mismatch and the final-EOS gap (`RL_GAP_TOLERANCE`, `RL_TERMINAL_GAP`). A prefill costs about
  a third of the `forward_backward` that follows on the same tokens.
- **Alternative considered:** verify inside `forward_backward` (our RL design: training forward = verification),
  which saves the prefill. Set aside: the customer would have graded tokens we later refuse, and their loss would
  silently drop rows.
- **Logprobs returned to the customer are the verifier's**, under the exact requested weights. Their importance
  ratio (`importance_sampling`, `ppo`, `cispo`, `gspo`) is then computed against the true sampler logprobs, with no
  vLLM/Megatron mismatch, which Tinker itself does not offer.

### Substitution: proposed NOT at sample time

Our RL loss substitutes the validator's pick v* at mismatched positions because it has no importance ratio (one step
per checkpoint, ratio 1). Here:

- a substituted token makes the rest of the sequence a continuation the miner drew for another prefix;
- the customer's loss carries an importance ratio already, and the residual mismatches are honest numeric noise
  bounded by the gap tests;
- so we deliver the miner's tokens that pass the gap tests, with the verifier's logprobs. A sample that fails the
  floor or a gap is re-leased, never patched.

This differs from the earlier idea of substituting before delivery: **to decide**.

## 4. `match_floor`

- Per sampling client, default 0.90 (`RL_ROLLOUT_MATCH_FLOOR`), range [0.80, 0.99]; set through the extension
  field, or per API key.
- A higher floor costs more re-leases (latency, and miners with fp8/quantized kernels drop out of the job). The
  price per matched token does not change.
- Rollouts with fewer than 20 drawn positions are judged by the gap tests only (as in RL).

## 5. Market and latency

- **Supply:** contracted miners of a task `tinker:<base model>` (order contracts, `corpus/order_contracts.py`):
  sealed price per miner, capacity reserved, replacement of a miner who leaves. Demand signal: the queue of open
  sample jobs.
- **Latency is the main risk.** A Tinker `sample` returns in seconds; a lease round trip, an adapter download
  (~100-350 MB for rank 32 on 8B) and the verification add to that. Targets to measure: adapter fetch once per
  export per miner, warm adapters kept by LRU, lease pull long-polling.
- **Fallback:** if no miner takes a job within T seconds, the gateway's own GPU samples it (it holds the weights).
  Billed as trainer GPU-hours, logged as `sample/fallback_share`. The product works with zero miners.

## 6. Inflight weights

`save_weights_for_sampler(kind="inflight")` (SDK 0.42) asks for mutable weights without a version per token: the
async recipes. Today the gateway treats it as a snapshot (contract respected). With miners, inflight maps to our
lag model: a miner may sample with any export of the session up to `lag_target` behind, verification runs against
the latest one, and staleness costs match (hence pay). This is where the internal lag lives.

## 7. Risks and open questions (for the user)

1. **The customer's adapter goes to miners.** Unavoidable: whoever samples needs the weights. Decided: all runs
   are public at launch. A private tier, if ever, never uses the market: it samples on our GPUs (the fallback
   path), priced per GPU-hour.
2. **Substitution at sample time** (section 3). Proposed: no.
3. **Base models:** Qwen3-8B first; which next (Qwen3.5-9B is the cookbook 0.8 default model).
4. **Verifier capacity:** one GPU of prefill per pod; enough for one customer's 8B LoRA run, to be measured.
5. **`stable_reinforce`** (cookbook 0.8's default loss) needs `record_stability_info` on `sample`: its semantics are
   undocumented. Refused with a clear message for now.

## 8. Work plan (estimates)

| # | Piece | Where | Days |
|---|---|---|---|
| 1 | Adapter export -> R2, ref in `save_weights_for_sampler` | fork (gateway) + Catalyst | 1 |
| 2 | Sample job queue + lease path for `tinker:<model>` on order contracts | Catalyst controller | 2-3 |
| 3 | Miner: multi-LoRA vLLM, adapter cache, forced draw per job | Catalyst miner | 2 |
| 4 | Verifier on the gateway rollout GPU (prefill, fp32 head, picks, gaps, logprobs) | fork | 2-3 |
| 5 | `match_floor`, re-lease with the same nonce, fallback sampling | fork + Catalyst | 1-2 |
| 6 | GPU end-to-end: cookbook rl_loop with 2 local miners, latency measured | lab | 1 |

Then the public gateway (keys, sessions, billing, checkpoint download): step 3.
