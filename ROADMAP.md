# Roadmap

From a task to a specialist that keeps improving. What is live, what comes
next, and what comes later, with no dates until we are sure to hold them.
Shipped milestones move to the bottom.

Last updated: 2026-12-24.

## At a glance

| Live | Next | Later |
| --- | --- | --- |
| Train a specialist with RL on Qwen4 | An environment engine on the network | Close the loop: self-improving agents that learn from their own production runs |
| Bring your own environments and graders | A real-time API per token, public or private | Confidential training and serving on network GPUs |
| Batch and evaluations, with your specialist | Builders earn on every call to their specialist | The largest decentralized RL run ever |
| A public page for every run by default; private training on request | An open specialist that beats the frontier on its task | |
| | Code and agentic tasks from the catalog, in training | |

## In more detail

**Live.** Managed LoRA RL on Qwen4-35B-A3B: math, science and instruction
following from the catalog, or your own environments and graders. Use your
specialist in batch generation and evaluations. The page of a run shows its
progress, its rewards and its settings; files, environments and weights are not
published. Full fine-tuning and your own RL loop (Tinker-compatible) are not
open yet. Private training is available on request.

**Next.**
- An environment engine on the network: we build our own RL environments,
  with realistic tasks, real tools and graders a model cannot game. They train
  strong open models on Bittensor, and labs can use them too.
- A real-time API for every specialist, priced per token, on public or private
  endpoints.
- Build once, earn on every call: builders earn a share of every call to
  their specialist, and the network serves it.
- An open specialist that beats a frontier model on a public benchmark, on its
  task.
- Code and agentic tasks from the catalog in training: software engineering,
  terminal tasks.
- More base models for RL, smaller and larger.

**Later.**
- Close the loop: agents that learn from their own production runs, so a
  specialist keeps improving after it ships. Production data stays with its
  owner.
- Reliquary Private: confidential training and serving on network GPUs, with
  hardware isolation (TEE).
- The largest decentralized RL run ever.

## Shipped

- Teutonic-I-Reliquary: 9B, 43.6 % on SWE-bench Verified, every RL rollout from
  the network, 11 days of training on more than 11 GPU models.
- Gumbel Substitution paper ([arXiv:2611.27375](https://arxiv.org/abs/2611.27375)).
- Reliquary-4B: RL only from Qwen3-4B-Base, MATH-500 37.2 → 72.6.
- Verified batch and evaluation orders served by the network.

See [VISION.md](VISION.md) for why.
