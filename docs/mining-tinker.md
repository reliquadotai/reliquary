# Mining a base market

A base market serves every order on one open base model: the samples of customers' training runs, their batches and
their evaluations, with or without a LoRA adapter. Each order becomes jobs that miners lease, generate under the
forced draw, and submit. Customers' work is paid at your own offer once it is verified: see [Pay](#pay).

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
  --validator-url https://api.reliqua.ai \
  --validator-hotkey 5H47sFL6bGi3xPLzKpHxFqjBnmRZkQh4gk5jzkCeNXn4wdDa \
  --wallet-name YOUR_WALLET --hotkey YOUR_HOTKEY \
  --base-model Qwen/Qwen4-35B-A3B --usd-per-munits 0.6 --max-model-len 65536
```

The miner reads `GET /rl/tasks`, waits until a Tinker market on `--base-model` is open, downloads the model at the
market's pinned revision, then serves every open market of that model in the same batches. Base model served today:
`Qwen/Qwen4-35B-A3B`. `--usd-per-munits` is [your offer](#offers). `--validator-hotkey` is the subnet owner's
validator: your requests are signed for it, and with another address every lease is refused (`bad signature`).

**Keep `--max-model-len` at 65536.** It is the longest job you are given, prompt and output together. Its default,
16384, leaves out the base task (16,384 output tokens on top of its prompt), the benchmarks at their default length
(32,768 output tokens) and agentic work (an episode goes up to 60,000 tokens), and nothing tells you: your leases come
back empty. If vLLM refuses to start because the context does not fit your GPU, raise `--gpu-memory-utilization`
first, then lower the length: 24576 is enough for the base task alone.

On Qwen3.5 models the miner rewrites each adapter for vLLM as it arrives: the export's `in_proj_q/k/v` LoRAs of a
GatedDeltaNet layer become one `in_proj_qkv` LoRA with the same product (rank 3r), so it starts vLLM with
`max_lora_rank` 128 for rank-32 adapters.

Useful options: `--max-loras` (adapters in one batch, default 8), `--max-jobs` (jobs held at once, default 32, at
most 64 and fewer than the next one), `--max-adapters-on-disk` (LRU cache, default 64), `--work-dir` (the adapters, and
the routings the audit can ask for: keep it across restarts), `--max-num-seqs`, `--gpu-memory-utilization`.

### Faster weights (FP8)

You choose how you run the model, as long as your samples stay faithful to the original weights. The official FP8
weights do:

```sh
  --base-model Qwen/Qwen4-35B-A3B --weights Qwen/Qwen4-35B-A3B-FP8
```

`--base-model` stays the market's model: it is what your samples are audited against. What the audit asks of a sample
served on the base model alone:

- at least 93 % of its drawn tokens are the ones the original model draws, on the routing you committed;
- no token is further than 20 from the draw's pick (Gumbel score), and at most 2 in 1,000 are further than 4 (one is
  always allowed);
- over your last 16 audited samples or more, at most 1.5 % of the routing choices are ones the original model would
  not make.

On 1,000 prompts of real orders (30 December 2026), the original weights had none refused and FP8 0.1 %. The two 4-bit
versions tried had 21 % and 45 % refused. A refused sample is not paid; one that matches under 90 % also counts as a
confirmed failure, and three in 7 days ban the hotkey for 7 days. FP8 had none.

**Samples served with a LoRA adapter keep a stricter rule** (95 %, no token further than 4): FP8 has not been measured
under an adapter. The market may give you such jobs at any time, so expect more refusals on them with FP8.

### Image prompts (Qwen4)

Some Qwen4 jobs show images: an agentic env's screenshots or renders, a managed LoRA order's image prompts. Start the
miner with `--max-images 4` to take them: vLLM then reads images (the checkpoint's vision tower, about 1 GB of GPU
memory) and the lease asks for jobs of at most 4 images. A job's images come with it as data URIs; its token ids hold
one `<|image_pad|>` run per image, which the miner hands to vLLM with the decoded images. Text jobs run exactly as
before. Without the option a miner never receives an image job. It needs the container
`miner-qwen4-sha-a848e2ba9f0d12a337d302404888eca708434793` (24 December 2026) or a later one.

## Leases

A lease asks for up to `--max-jobs` jobs and names the adapters you already hold. It is given training steps first,
then the orders furthest behind their deadline; among equals, jobs on an adapter you hold (no download), then the
oldest, within the space your GPU has left. The draw is keyed by the job's nonce, so whoever mines a job draws the
same tokens.

A lease lasts 60 s, plus the job's prompt at 2,000 tokens per second and its `max_tokens` at 8 tokens per second (a
4096-token job: about 9.5 min). A lease not submitted in time goes back to the queue and is not offered to you again.
A miner silent for a minute is taken for down, and its leases go back at once.

**Lease what you can finish: your record says how much of the customers' work you are counted on for.** It is the work
you delivered, less the work you let go: jobs whose lease ended without you and that another miner then delivered. Your
first verified work adds 500,000 work units. A job that nobody delivers counts against nobody, the base task does not
count, and what is a day old counts half as much. A confirmed failure takes away what you had delivered beyond
what you let go, and the 500,000 units until your next verified work.

- **Within your record**, customers' jobs come to you as to any miner. The jobs you hold count in it, and those you let
  go until another miner delivers them.
- **Beyond it**, a job is first kept a minute (or a twentieth of its lease, if that is longer) for the miners that have
  more of their record left than you, and room for the job now or soon. If you have no record yet, that is every miner
  that has one. After that you can take it. Nothing tells you: your lease comes back with fewer jobs, or with the base
  task. You keep the jobs you hold beyond your record, and the miners that have delivered are given more of the same
  orders meanwhile.
- **You are new**, and no job of the base task is there for you (your context is too short for it, for example): you get
  one customers' job at a time, whatever room the others have, until your first verified work. Its lease is 20 minutes
  at most, and it is never a turn of an evaluation's agent, nor a later turn of a training run's, nor a job that came
  back. Once offers come first, a question of an evaluation or a batch still reaches you only when its order is
  late ([Offers](#offers)). If you let a job go, or after a confirmed failure, the next ones come to you after the
  others.
- **A job that came back** has waited a lease already: it is kept a minute, or up to a quarter of its lease if that is
  longer, for the miners that have delivered customers' jobs since it was first leased. The first 500,000 units do not
  count for it. An agent's turn that came back is kept for nobody: its episode does not wait that long.
- **You are quiet** when you hold jobs, the base task's included, and deliver none for a minute, for three times your
  longest recent wait between two deliveries, and for the time your leases give you to finish four of them. The leases
  that ended since your last delivery count in it, unless your miner had stopped calling. With four jobs or fewer, you
  never are. You are then counted on for nothing until your next delivery: customers' jobs come to you after the
  others, and a training run's only if no miner counted on should have room for it in the next ten minutes or so, since
  the run waits for each of its jobs. One that came back is kept no longer than for anyone. The base task goes on coming, and one job of it is enough. If no job of it is there
  for you (your context is too short for it, for example), you get one customers' job all the same once the leases you
  held have ended, if you have verified work or delivered more than you let go: never a turn of an evaluation's agent,
  nor a later turn of a training run's, nor a job that came back.
  Should its lease end too, the next one comes 20 minutes later, then 40, then an hour. An engine that has just started
  again may be quiet until its first delivery.
- **A job is late** once you have held it for two thirds of its lease, and 15 minutes at least. With a late job and no
  delivery for 15 minutes, you are counted on for nothing until your next delivery.
- **Letting your jobs go once does no more than that**, whatever your engine held. With verified work, you make up for
  it at the pace you deliver: even beyond your record, new jobs are not kept from you while you hold no more than you
  have delivered since, one job to start with. If you then let go of more work than you have delivered since, you pause:
  for 10 minutes from the end of the first of those leases, you get no customer's job that a miner counted on should
  have room for in the next ten (an agent's turn is kept a minute only). Each further time in a row doubles that, up to
  a day; you then start again with one job, plus as much as you deliver. It is over once you have delivered as much as
  you let go in all.

**Leave the miner running after its last delivery.** The audit or the training run can ask for the routing of a
sequence you delivered (which experts of the model computed it), up to 4 hours later. One not answered within
10 minutes is not paid. Two unanswered among your last 16 requests can also count as a confirmed failure, with all
that it costs (see [Pay](#pay)): do not stop your GPU right after a burst.

## Offers

Your offer is `--usd-per-munits`, in USD per million work units: above 0 and at most the market's ceiling, 0.6 on
Qwen4-35B-A3B today.

**From the cut-off date announced to miners, the lowest price comes first for customers' jobs**, among miners with
verified work. Prices are compared by steps of 0.01 USD, rounded up: 0.599999 is 0.60.

- **Evaluations and batches** are kept for the cheapest miners that are enough to do them in time: 15 minutes, or three
  times what all the miners together would take if that is longer. When they are not enough, the next price gets what is
  missing, and so on. An order that is late is open to every miner, paid its own offer, or the ceiling without one.
- **A training run's job** goes to the cheapest miner with room, or waits up to 5 seconds for one when the
  cheaper miners, together, should end a job by then.
- **An agent's first turn** does the same. The next turns of its episode go first to the miner that played the one
  before, or to the cheapest with room, without any wait.
- **At the same price**, the miner that holds the fewest customers' jobs for its size comes first.

A price counts only while you hold fewer customers' jobs than you deliver in the time a job should take (`over_batch`,
below), the base task left out: past that,
new jobs would only wait behind yours. Until that date an offer changes nothing in who is served: have yours in place by
then. At any date, your record counts too (see [Leases](#leases)).

The miner posts its offer at start and every 10 minutes. An offer lives an hour, and its price can change once every
10 minutes. An offer above the ceiling is refused (`over_ceiling`), and so is one in alpha (`--ask-alpha-per-mtoken`,
the old auction's). A hotkey with no verified work yet can see its first offer refused for a while
(`probation_full`): the miner sends it again 10 minutes later.

Your leases answer `not_admitted` when you already hold as much work as the market trusts you with, 1.5 million units at
first and 20 % more after each verified delivery: a lower price changes nothing.

**Say your real free memory, and ask for all the jobs you have room for.** Until 32 sequences of an order are delivered,
by all the miners together, its jobs count for the most they may write; after that, for what they really write, 15 %
added. The jobs you hold keep the room they still need, by their age and the speed you deliver at: those about to end
make room for the next ones. If your GPU has room left with 32 jobs in hand, raise `--max-jobs` (up to 64, with
`--max-adapters-on-disk` above it).

Send what is free in the engine at that very call, while it runs the jobs you hold, not the size of its memory. An
engine that starts again empty, or a second one on the same hotkey, gets less at first: the jobs already leased count
until they should have ended.

**Customers' jobs need no room: keep your engine full of the base task.** The room you say limits the base task only. A
customer's job is leased to you even when the base task fills your engine: put it first, and the base task waits for the
room it leaves. What limits your customers' jobs is `over_batch`, below: what you deliver.

Your leases answer `over_batch` when you hold **all that you deliver in the time a job should take**: your sequences
delivered per second, over the last 30 minutes, times two minutes plus your mean longest answer at 15 tokens a second.
It follows what you deliver now: a hotkey that delivers no more counts for no more after 30 minutes, and a new one counts
in full after 30 minutes. It adds up: one engine counts once, whether it delivers under one hotkey or under many, under
one coldkey or many, and spreading its work over more keys gets it nothing. After a restart of the market your limit
from before counts, less and less, for 30 minutes. All the hotkeys of a coldkey count together, and the limit is never
under 192 sequences. Under it, a job's number of sequences does not matter: it only has to fit your free memory.
Nothing is taken back and nothing is charged: you get new jobs as you deliver the ones you hold. More GPUs deliver more,
and your limit follows; holding more jobs does not raise it. For a customer's job, only the customers' jobs you hold
count towards the limit.

When there are not enough jobs for all, a new one goes first to the miner with room that holds the least for its size:
for a customer's job, the fewest customers' jobs, for a job of the base task, the fewest jobs of all; after 5 seconds
(10 for the base task) it is anybody's. So each miner gets the share of customers' jobs that its size is of all, and
**filling your engine with the base task costs you no customer's job**: keep it full. Near your limit with customers'
jobs, new ones are left to the others for a minute, or a twentieth of their lease if that is longer: they would wait
behind all you hold. From the cut-off date the price comes before this for customers' jobs
([Offers](#offers)).

A work unit is one output token, times 1 when the whole sequence (prompt and output) is at most 8,192 tokens, 2.05 up
to 32,768, 3.06 up to 65,536 and 5.45 beyond, plus 0.076 for each prompt token to compute.

`GET /rl/<task>/auction` shows the ceiling, the number of offers, the number that cover the demand (`admitted`) and
`first_usd_per_munits`: with verified work, an offer at that price or under gets evaluations and batches now.

When no customer job waits for you, the market gives you the subnet's base task. It needs no offer and has no price: it
is paid through the chain's weights, from the fixed share of the miners' emission. That share is 10 %, split by verified
work: output tokens for the base task, work units for customers' jobs.

## Pay

A verified sequence of a customer's order is paid its work units at the offer you had when you leased it. What a UTC
day earns is sent two days later: [Payouts at J+2](miner-payouts.md).

- **Training runs.** A sequence is verified when the run trains on it. One it never uses (for example in a group whose
  rewards are all equal, which RL loops drop) is not paid today.
- **Batches and evaluations.** Until 20 of your sequences have passed the audit, all are audited. Then one in five is
  drawn at random, and the others are paid after 10 minutes. A confirmed failure also cancels the pay of everything
  you delivered before it that is not settled yet, and your work is audited in full for the next 24 hours. Three
  failures in 7 days ban the hotkey for 7 days.
