<p align="center">
  <a href="https://www.reliqua.ai">
    <img
      src="docs/assets/readme/reliquary-hero.svg"
      alt="Reliquary, the open engine for specialist models"
      width="100%"
    />
  </a>
</p>

<h1 align="center">Train specialists in the open. Beat the frontier.</h1>

<p align="center">
  <strong>The open engine for specialist models.</strong><br />
  Frontier-scale reinforcement learning on the world's GPUs, built on Bittensor subnet 81.
</p>

<p align="center">
  <a href="https://github.com/reliquadotai/reliquary/actions/workflows/validator-tests.yml">
    <img alt="Validator tests" src="https://github.com/reliquadotai/reliquary/actions/workflows/validator-tests.yml/badge.svg?branch=main" />
  </a>
  <a href="https://github.com/reliquadotai/reliquary/actions/workflows/cross-box-determinism.yml">
    <img alt="Grader determinism" src="https://github.com/reliquadotai/reliquary/actions/workflows/cross-box-determinism.yml/badge.svg?branch=main" />
  </a>
  <a href="https://github.com/reliquadotai/reliquary/actions/workflows/docker-image.yml">
    <img alt="Validator image" src="https://github.com/reliquadotai/reliquary/actions/workflows/docker-image.yml/badge.svg?branch=main" />
  </a>
  <a href="LICENSE.md">
    <img alt="MIT License" src="https://img.shields.io/badge/license-MIT-e87a3e" />
  </a>
</p>

<p align="center">
  <a href="https://www.reliqua.ai">Start training</a>
  ·
  <a href="VISION.md">Vision</a>
  ·
  <a href="ROADMAP.md">Roadmap</a>
  ·
  <a href="https://www.reliqua.ai/research">Research</a>
  ·
  <a href="https://huggingface.co/ReliquaryForge">Models</a>
  ·
  <a href="docs/mining-tinker.md">Bring a GPU</a>
</p>

---

The most capable AI is trained inside a handful of labs. We think the frontier
should be open.

No open model will beat the closed labs at everything. But the best model for a
task doesn't have to be the biggest one: a small open model, trained with enough
reinforcement learning on that task, can beat the frontier on it. Until now, that
much RL lived inside a few labs. Reliquary opens it up. Anyone can train a
specialist, in public, on GPUs all over the world, and every token is verified.

## Build a specialist

One loop, three products. Your specialist is a LoRA on an open base model:
Qwen4 today, with more and larger models to follow. Batch, Eval and RL are
open to everyone.

| | What it does | Status |
| --- | --- | --- |
| **Batch** | Generate training data for your task from a pinned open model | Live |
| **Eval** | Measure a model against its base and the frontier, every answer inspectable | Live |
| **RL** | Hosted LoRA training: RL on your own tasks and graders, no cluster to run | Live |
| **Use per token** | Run your specialist in batch and evals, with no GPU to rent | Live |
| **Real-time API** | Call any specialist per token, like any hosted model | Coming soon |
| **Builders earn** | When others call your specialist, you earn | Coming soon |

**Why open.** Research compounds when it's shared. Every run on
Reliquary has a public page by default: its progress, its rewards and its settings, under a
pseudonym. Your files, your environments and your weights are not published. Bringing a GPU
needs no permission, and neither does training.
[Live network dashboard →](https://www.reliqua.ai/dashboard)

### Quickstart

Batch and evaluations speak the OpenAI Batch API. Point your usual SDK at
Reliquary with a workspace key from [the app](https://app.reliqua.ai/keys); each JSONL line names a Hugging Face model in its body.

```python
from openai import OpenAI

client = OpenAI(base_url="https://api.reliqua.ai/api/openai/v1", api_key="YOUR_WORKSPACE_KEY")

batch_file = client.files.create(file=open("requests.jsonl", "rb"), purpose="batch")
batch = client.batches.create(
    input_file_id=batch_file.id,
    endpoint="/v1/chat/completions",
    completion_window="24h",
)
print(batch.id, batch.status)
```

RL runs, evaluations on your graders and the full HTTP reference:
[app.reliqua.ai/docs](https://app.reliqua.ai/docs/api-reference/overview).

## Frontier-scale RL, verified

Rollouts take most of the compute in RL: the model tries each task again and
again, and every attempt is graded. That work splits into millions of independent
pieces, so it doesn't need a datacenter. Reliquary sends it to GPUs all over the
world, from gaming cards to idle cluster capacity. Miners compete on price, and
only work that checks out gets paid.

**It already trains real models.** The trainer generated zero rollouts. Miners did
all of it.

| Model | Made by the network | Result |
| --- | --- | --- |
| [**Teutonic-I-Reliquary**](https://www.reliqua.ai/research/teutonic-i-reliquary) · 9B | ~4.5 B SFT tokens, all RL rollouts, all evaluation samples | **43.6 %** SWE-bench Verified, vs **35.1 %** for Qwen3.5-9B |
| [**Reliquary-4B**](https://www.reliqua.ai/research) · RL only, from Qwen3-4B-Base | 6.6 M RL rollouts | MATH-500 **37.2 → 72.6**, AMC23 **15.6 → 47.5** |

Teutonic-I-Reliquary trained for 11 days on rollouts from more than 11 GPU models
across seven environments. Miners kept generating while the trainer published a
new checkpoint after every step. Every GPU that joins adds capacity; the trainer
stays the same size.

## Research paper

[Gumbel Substitution: Removing Sampler Drift from RL Without Trusting the Sampler](https://arxiv.org/abs/2611.27375)  
arXiv:2611.27375 [cs.LG], submitted November 20, 2026. Preprint.

[Paper](https://arxiv.org/abs/2611.27375) · [PDF](https://arxiv.org/pdf/2611.27375) · [BibTeX](https://arxiv.org/bibtex/2611.27375) · [Model weights and model card](https://huggingface.co/ReliquaryForge/Teutonic-I-Reliquary)

## How it works

- **Miners generate.** Any NVIDIA GPU runs the current checkpoint, at its own pace.
- **The network verifies.** Each sample is checked against the published
  checkpoint, with a tolerance for differences between GPUs. Faked or substituted
  work earns nothing and never reaches training.
- **The trainer only trains.** Groups where some attempts succeed and others fail
  carry the learning signal. They go to the trainer, and each new checkpoint goes
  straight back to the network.

## Where it goes

- **Next:** a real-time API for every specialist, priced per token. A LoRA shares
  its base model with thousands of others, so one more specialist costs almost
  nothing to serve, and the long tail of tasks becomes worth training for. The
  people who build the specialists others use earn from every call.
- **Research:** new open models trained by the network, and the largest
  decentralized RL run ever.
- **Private:** the same RL for teams that can't train in public, first run by our
  team, then on network GPUs with hardware isolation (TEE).

The roadmap is public and updated as we ship: [ROADMAP.md](ROADMAP.md).

We think AI should stay in humanity's hands: open models, and an open way to
train them. [Read the vision →](VISION.md)

## Bring a GPU

Set your price in USD per million work units, up to the market's ceiling (0.6
today). From the cut-off date announced to miners, the cheapest offers get
customers' jobs first, and the base task needs an offer. Keep the context length
below: with the default one, you get neither the base task nor agentic work.

```sh
reliquary mine-tinker --validator-url https://api.reliqua.ai \
  --validator-hotkey 5H47sFL6bGi3xPLzKpHxFqjBnmRZkQh4gk5jzkCeNXn4wdDa \
  --wallet-name YOUR_WALLET --hotkey YOUR_HOTKEY \
  --base-model Qwen/Qwen4-35B-A3B --usd-per-munits 0.6 --max-model-len 65536
```

Full guide: [Mining a base market](docs/mining-tinker.md).

## In the open

Generation is decentralized today; the validator, the graders and the trainer are
still run by us. Verification shows that a sample came from the published
checkpoint, not that a grader or the trainer is correct. Each model result comes
from one run, published with its weights, setup and limits.

## Local development

```bash
git clone https://github.com/reliquadotai/reliquary.git && cd reliquary
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
pytest -q --ignore=tests/gpu --ignore=tests/integration/test_grader_e2e.py
```

| Guide | Purpose |
| --- | --- |
| [Architecture](ARCHITECTURE.md) | Where each product runs in the code |
| [Mining a base market](docs/mining-tinker.md) | The command, offers, adapters |
| [Orders](docs/orders.md) | How batch and evaluation orders are built, audited and delivered |
| [Validating](docs/validating.md) | Running a validator |

[MIT License](LICENSE.md) ·
[Contributing, security and support](https://github.com/reliquadotai/.github)
