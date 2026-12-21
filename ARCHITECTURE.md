# Architecture

Where each product runs in the code. Read this before debugging an order.

## One market per base model

Every order — batch generation, evaluation, agentic episodes, managed LoRA RL — runs on the **market of its base
model**. Miners keep that base loaded and generate in batches; an order only adds a LoRA adapter (or none). There is
no per-order miner pool and no per-order model download.

```
platform ──> admin (registry) ──> RL supervisor ──> one base market per base
                                                        │   board of jobs, leases, audit, pay
miners ──> RL front  /rl/<job>/... ────────────────────┘
                                                        │
              trainer (Tinker gateway) <── lora_rl loop ┘   RL orders only
```

| Step | Package | Entry point |
|---|---|---|
| Orders created, registry signed | `reliquary/admin` | `reliquary admin serve` |
| One market process per base | `reliquary/validator/rl_supervisor.py` | `reliquary rl supervise` |
| Miner and status routing (`/rl/<job>/…`, `/corpus/jobs/<job>/status`) | `reliquary/validator/rl_front.py` | `reliquary rl front` |
| Market: board, leases, admission, audit, settlement | `reliquary/base_market` (`runtime.py` is the process) | started by the supervisor |
| What each product feeds the board | `base_market/orders.py` (batch, eval), `episodes.py` + `turns.py` (agentic), `tinker_market` (RL sampling) | |
| Background work when no order is open | `reliquary/base_task` | |
| Managed LoRA RL loop | `reliquary/lora_rl` | `reliquary rl lora-loops` |
| Trainer gateway pod (Miles) | `reliquary/tinker_market/gateway_pod.py` | |
| Miner client | `reliquary/tinker_market/miner.py` | `reliquary mine-tinker` |
| Payout ledgers, J+2 payer | `reliquary/ledger` | `reliquary ledger …` |
| Validator weights | `reliquary/validator/weight_only.py` | `reliquary validate` |
| Agentic sandboxes | `reliquary/sandbox`, `reliquary/agentic` | |
| Model families and LoRA shapes | `reliquary/models` | |

## Checking an order

The order's job id is its registry task id. Its status is the base market's
`GET /corpus/jobs/<job>/status`, relayed by the RL front. `submissions_accepted` rises first; a prompt only counts as
complete once all its answers are in and audited.

## Not the order path

`reliquary/corpus` and `reliquary/environment` hold job specs, graders and environments the market reuses. The
former per-order control (`corpus order-control`) is retired: an error from it about a job field it does not know
says nothing about a market order.
