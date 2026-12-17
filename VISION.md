# The frontier should be open

The most capable AI is trained inside a handful of labs. We think it should stay
in humanity's hands: open models, and an open way to train them.

No single open model will beat the closed labs at everything. Thousands of open
specialists can beat them, one task at a time. The best model for a task doesn't
have to be the biggest one: a small open model, trained with enough reinforcement
learning on that task, can beat the frontier on it.

Two things have stood in the way. Reinforcement learning takes more compute than
anyone outside a few labs can afford. And a specialist used to need its own GPU
just to be used.

Reliquary removes both.

- **The world's GPUs do the RL.** Rollouts are most of the compute in
  reinforcement learning, and they split into millions of independent pieces.
  Reliquary sends them to GPUs all over the world, from gaming cards to
  datacenters, and verifies every token against the exact checkpoint before it
  trains anything. Capacity grows with the network, not with one provider's
  cluster.
- **A specialist is a LoRA.** It shares its base model with thousands of others,
  so one more specialist costs almost nothing to serve. It can be used per token,
  like any model, and the long tail of tasks becomes worth training for.

Everything is open by default. Every run is public, with its recipe,
environments, curves and weights, so results can be checked, cited and built on.
Nobody needs permission to train, to bring a GPU, or to use what gets built.

The network already pays the people who bring GPUs. Next, it pays the people who
bring models: when others call your specialist, you earn.

That is the frontier we want: the best model for every task, trained in public,
by anyone, and owned by everyone.

Built on [Bittensor](https://bittensor.com), subnet 81. See the
[roadmap](ROADMAP.md) for what ships when.
