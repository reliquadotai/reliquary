# Roadmap

What we are building, in three lines: the product that trains open specialists,
the research that pushes how far decentralized RL can go, and private training
for teams that can't train in public. The first release is close; after that,
no dates until we are sure to hold them.
Shipped items move to the bottom.

Last updated: 2026-12-17.

## Product

| Now | First release | Next | Later |
| --- | --- | --- | --- |
| Batch generation and evaluations on pinned open models, with pilot users | Batch, Eval and RL open to everyone | More base models for RL, including larger ones | |
| | Hosted LoRA RL: train a specialist on your tasks and graders | A real-time API for every specialist, priced per token | |
| | Qwen4 as the base model | Builders earn when others call their specialist | |
| | Specialists usable per token in batch and evaluations | | |
| | Every run public, with a live dashboard | | |

## Research

| Now | Next | Later |
| --- | --- | --- |
| Teutonic-I-Reliquary: 9B, 43.6 % on SWE-bench Verified, every RL rollout from the network | New open models trained by the network | The largest decentralized RL run ever |
| Gumbel Substitution paper ([arXiv:2611.27375](https://arxiv.org/abs/2611.27375)) | | |

## Private

| Now | Next | Later |
| --- | --- | --- |
| On request | Private runs managed by our team, on dedicated infrastructure | Reliquary Private: confidential training on network GPUs with hardware isolation (TEE) |

## Shipped

- Reliquary-4B: RL only from Qwen3-4B-Base, MATH-500 37.2 → 72.6.
- Teutonic-I-Reliquary: 11 days of training on rollouts from more than 11 GPU models.
- Verified batch and evaluation orders served by the network.

See [VISION.md](VISION.md) for why.
