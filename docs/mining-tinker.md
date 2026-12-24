# Mining Tinker orders

A Tinker order is a customer's own RL (or SFT) loop, written against the Tinker API, whose sampling is done by
miners. The customer's gateway trains a LoRA adapter on a frozen base model; every `sample` call the customer makes
becomes jobs that miners lease, generate under the forced draw, and submit. Each submitted sequence is verified
inside the training forward that uses it, and paid per verified token.

What changes from the other tasks:

- **One base model, many adapters.** You load the base model once; customers' adapters (rank <= 32, a few hundred
  MB each) are downloaded and hot-swapped in the same vLLM batches. No full checkpoint per step.
- **No prompt choice, no reward.** A job is one prompt of the customer's loop with `n` sequences to generate. You do
  not pick prompts and nothing is graded on your side: the customer grades in its own loop.
- **Latency matters.** The customer's loop waits for its samples. Traffic comes in bursts, one per training step.

## Requirements

- One GPU with 80 GB or more per base model (A100 80 GB, H100, H200, B200; an A100 80 GB was tested on
  Qwen3.5-9B against a gateway on H200).
- The miner install of [Mining orders](mining-orders.md#install-and-update) (vLLM 0.30.0 is the only engine the
  forced draw accepts).
- A registered hotkey on the subnet.

## Run it

```sh
reliquary mine-tinker \
  --validator-url https://api.reliqua.ai --validator-hotkey <validator ss58> \
  --wallet-name YOUR_WALLET --hotkey YOUR_HOTKEY \
  --base-model Qwen/Qwen3.5-9B
```

The miner reads `GET /rl/tasks`, waits until a Tinker market on `--base-model` is open, downloads the model at the
market's pinned revision, then serves every open market of that model in the same batches. `--rl-task <task>` serves
one market only. Base models served today: `Qwen/Qwen3-8B`, `Qwen/Qwen3.5-9B`.

On Qwen3.5 models the miner rewrites each adapter for vLLM as it arrives: the export's `in_proj_q/k/v` LoRAs of a
GatedDeltaNet layer become one `in_proj_qkv` LoRA with the same product (rank 3r), so it starts vLLM with
`max_lora_rank` 128 for rank-32 adapters.

Useful options: `--max-loras` (adapters in one batch, default 16), `--max-adapters-on-disk` (LRU cache, default 64),
`--max-jobs` (jobs per generation batch, default 32), `--max-model-len` (default 16384), `--max-num-seqs`,
`--gpu-memory-utilization`.

### Image prompts (Qwen4)

Some Qwen4 jobs show images: an agentic env's screenshots or renders, a managed LoRA order's image prompts. Start the
miner with `--max-images 4` to take them: vLLM then reads images (the checkpoint's vision tower, about 1 GB of GPU
memory) and the lease asks for jobs of at most 4 images. A job's images come with it as data URIs; its token ids hold
one `<|image_pad|>` run per image, which the miner hands to vLLM with the decoded images. Text jobs run exactly as
before. Without the option a miner never receives an image job.

## Leases

A lease asks for up to `--max-jobs` jobs and names the adapters you already hold: jobs on those come first (no
download), then the oldest, up to 256 sequences (one batch). A lease lasts 60 s plus the job's `max_tokens` at 8
tokens per second (a 4096-token job: about 9.5 min). A lease not submitted in time goes back to the queue and is not
offered to you again; there is no other penalty. The draw is keyed by the gateway's nonce, so whoever mines a job
draws the same tokens.

## Offers (markets priced by auction)

A Tinker order is priced by the same token auction as corpus orders: post an offer, the alpha per million verified
tokens you work for and the jobs you hold at once:

```sh
reliquary mine-tinker ... --ask-alpha-per-mtoken 0.4 --ask-capacity 16
```

The miner posts it to each market at start and every 10 minutes (an offer lives an hour). Jobs go to the cheapest
offers first, up to each one's capacity; a job is paid the higher of your offer and the price of the moment. A
lease you let expire charges you its price times the mean job size, taken back from your next paid samples; our
own outages never charge. Until the markets apply the auction, and while you post no offer, you are served at the
ceiling. `GET /rl/<task>/auction` shows the market's state.

## Pay

A sequence is paid when the customer trains on it and the training forward admits it (the tokens are the forced
draw's, within the substitution gap). Pay follows the corpus path: per settlement period,
`min(cap, price x verified tokens)` split by verified tokens. A refused sequence is unpaid; a hotkey whose recent
verdicts are mostly refused takes a strike (suspect, then banned), as on the other tasks.

Sequences the customer never trains on (for example groups whose rewards are all equal, which RL loops drop) are
not paid today.
