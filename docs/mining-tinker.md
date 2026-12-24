# Mining a base market

A base market serves every order on one open base model: the samples of customers' training runs, their batches and
their evaluations, with or without a LoRA adapter. Each order becomes jobs that miners lease, generate under the
forced draw, and submit. Each submitted sequence is verified, a training run's inside the training forward that uses
it, a batch's or an evaluation's by the subnet's audit, and paid at your own offer.

- **One base model, many adapters.** You load the base model once; customers' adapters (rank <= 32, a few hundred
  MB each) are downloaded and hot-swapped in the same vLLM batches. No full checkpoint per step.
- **No prompt choice, no reward.** A job is one prompt with `n` sequences to generate. You do not pick prompts and
  nothing is graded on your side.
- **Latency matters.** A training run waits for its samples. Its traffic comes in bursts, one per training step.

## Requirements

- One H200 or larger GPU: Qwen4-35B-A3B alone takes about 114 GB.
- The image `ghcr.io/reliquadotai/reliquary-evaluation:miner-qwen4-sha-7ce65c384ee59cb7900a116faf63296188af0177`
  (22 December 2026) or a later one. It carries the vLLM build this model needs: the forced draw accepts no other.
- A registered hotkey on the subnet.

## Run it

```sh
reliquary mine-tinker \
  --validator-url https://api.reliqua.ai --validator-hotkey <validator ss58> \
  --wallet-name YOUR_WALLET --hotkey YOUR_HOTKEY \
  --base-model Qwen/Qwen4-35B-A3B --usd-per-munits 0.6
```

The miner reads `GET /rl/tasks`, waits until a Tinker market on `--base-model` is open, downloads the model at the
market's pinned revision, then serves every open market of that model in the same batches. `--rl-task <task>` serves
one market only. Base model served today: `Qwen/Qwen4-35B-A3B`. `--usd-per-munits` is [your offer](#offers).

On Qwen3.5 models the miner rewrites each adapter for vLLM as it arrives: the export's `in_proj_q/k/v` LoRAs of a
GatedDeltaNet layer become one `in_proj_qkv` LoRA with the same product (rank 3r), so it starts vLLM with
`max_lora_rank` 128 for rank-32 adapters.

Useful options: `--max-loras` (adapters in one batch, default 8), `--max-adapters-on-disk` (LRU cache, default 64),
`--max-jobs` (jobs held at once, default 32), `--max-model-len` (default 16384: you are given no longer job),
`--max-num-seqs`, `--gpu-memory-utilization`.

## Leases

A lease asks for up to `--max-jobs` jobs and names the adapters you already hold: jobs on those come first (no
download), then the oldest, within the space your GPU has left. A lease lasts 60 s, plus the job's prompt at 2,000
tokens per second and its `max_tokens` at 8 tokens per second (a 4096-token job: about 9.5 min). A lease not
submitted in time goes back to the queue and is not offered to you again; there is no other penalty. A miner silent
for a minute is taken for down, and its leases go back at once. The draw is keyed by the job's nonce, so whoever mines
a job draws the same tokens.

## Offers

Your offer is `--usd-per-munits`, in USD per million work units: above 0 and at most the market's ceiling, 0.6 on
Qwen4-35B-A3B today.

**From 2026-12-26 00:00 UTC, a miner without an offer gets no work**: its leases answer `no_offer`. Until then it is
paid the ceiling. Post yours before that date: a first offer can be refused for a while (`probation_full`), and the
miner sends it again only 10 minutes later.

The miner posts its offer at start and every 10 minutes. An offer lives an hour, and its price can change once every
10 minutes. Customers' jobs go to the cheapest offers first. When cheaper offers cover the demand, your leases answer
`not_admitted`. An offer above the ceiling is refused (`over_ceiling`), and so is one in alpha
(`--ask-alpha-per-mtoken`, the old auction's).

A work unit is one output token, times 1 when the whole sequence (prompt and output) is at most 8,192 tokens, 2.05 up
to 32,768, 3.06 up to 65,536 and 5.45 beyond, plus 0.076 for each prompt token to compute.

`GET /rl/<task>/auction` shows the ceiling, the number of offers and the number admitted.

## Pay

A verified sequence is paid its work units at the offer you had when you leased it. A refused one is unpaid, and a
hotkey with confirmed failures becomes suspect, then banned. What a UTC day earns is sent two days later:
[Payouts at J+2](miner-payouts.md).

A training run's sequence is verified when the run trains on it: one it never uses (for example in a group whose
rewards are all equal, which RL loops drop) is not paid today.
