# One path for every agentic environment

Status: design, to review. Supersedes nothing yet; extends `2026-11-29-agentic-customer-envs.md`.

## The problem

An agentic environment reaches a box by one of two paths today, and they differ at every layer.

| Layer | Our envs (SWE, DeepSWE, SWE-Pro, NL2Repo, TB 2.1, TMax) | Customer versions (incl. Harbor imports) |
|---|---|---|
| What an env is | a `verifiers` wheel of reliquary-environments at a pinned commit | a version `customer:<account>/<name>@<sha256>`: frozen `record.json` + `tasks.jsonl` |
| Gateway entry | one `verifiers:<id>==<version>` entry per gateway group, its options in `bootstrap.sh` | one generic entry, `reliquary_sandbox_verifiers.customer:sandbox_task` |
| Where env code runs | the env's Python hooks run in the gateway's scoring processes | only in the task's boxes (in-box runner, or Harbor's `test.sh`) |
| Images to a gateway | `groups/<group>/images.txt`, pulled once by `bootstrap.sh` | Worker `GET .../customer-versions`, `rq-customer-sync` writes files and pulls |
| Task source in Catalyst | `BridgedEpisodeSource` (`environment/bridged_swe.py`, ...) building the wheel's env | `CustomerEpisodeSource` (`customer_env/episode_source.py`) reading frozen files |
| Miners | install each env wheel at the order's commit (`miner/env_packages.py`, `miner-envs --sync`) | nothing to install: prompts come from the frozen files |
| Quality check | gold checks run by hand per wheel release | `Qualifier`: reference solution grades 1, no-op grades 0, on a sample |
| One more env | a wheel release, a new group in `bootstrap.sh`, a pin in Catalyst and in miners | an import |

The second path does everything the first does, with less trust placed in env code and no per-env code on our
machines or the miners'. Keeping both means every change (Cathedral, image delivery, RL, pricing) is done twice.

## Target

One unit: the **version**. Every agentic environment, ours included, is a qualified version served by the one
generic gateway entry.

- Ownership is an account: our envs belong to the Reliquary account, HF and Prime imports to a catalog account,
  customers' to theirs. Nothing in serving depends on the owner.
- Two declaration formats, both already served:
  - **Harbor**: per-task image, `tests/` staged in a pristine box, `test.sh` writes the reward
    (`customer_harbor`).
  - **verifiers v1 package**: the image ships the in-box runner, hooks `setup` / `finalize` / `score` run in the
    box (`customer`).
- One delivery: a gateway group serves a list of versions given by the Worker; `rq-customer-sync` writes their
  files and makes their images present (`docker pull`, or with Cathedral an import and a snapshot,
  `cathedral_pool`). `images.txt`, per-group entries and per-group options go away.
- One task source in Catalyst (`CustomerEpisodeSource`), one qualification (`Qualifier` / `harbor_qualify`).
- Miners install no env package.

## Migration of our envs

Each of our envs becomes a version made from what its wheel serves today: same tasks, same image digests, same
limits, tools and network profile. Per env:

1. **Pick the format.** Harbor where grading is shell commands plus a parse of their output (TB 2.1 is Harbor at
   its source; SWE-family grading is a test command and a log parser that can ship in `tests/`). verifiers v1
   where grading needs the env's own Python in the box. To check per env (open question 1).
2. **Freeze it**: `tasks.jsonl` + `record.json` under the Reliquary account, images pinned in our registry.
3. **Same grade**: replay archived final states of real episodes through both graders (old wheel on a gateway,
   new version on the generic entry) and require identical rewards on every one (target: 50 episodes per env,
   all splits served). A difference blocks the switch.
4. **Qualify** it like any version (reference solution where the env has one).
5. **Switch**: the group serves the version; orders and eval sets resolve the env's name to it (below). The old
   group drains, then is removed from `bootstrap.sh`.

Order: TB 2.1 (Harbor already), NL2Repo, SWE-bench Verified / Pro / DeepSWE / reliquary-swe splits, TMax last
(its tool logic is the most specific). New agentic envs (HF / Prime wave 1, TB 3.0) go through versions only,
from now on.

When the last env is switched: remove `images.txt`, the per-group cases of `bootstrap.sh`, `BridgedEpisodeSource`
and its per-env adapters, the miner env pins (`env_packages.py`, the `miner-envs` extra) and tell miners.

## Names, sealed sets and fingerprints

Eval sets, orders and RL profiles name our envs (`reliquary-swe`, `reliquary-terminal-bench`, ...), and the
catalog sets carry `grader_sha256` / `harness_sha256` (`eval/protocol.py`), which hash files of the old path
(`eval/signed_agentic.py`, `environment/agentic_swe.py`, the installed reliquary-sandbox).

- A name resolves to a version through one alias table outside the hashed files (as `orders.graders` does for
  customer graders): `reliquary-terminal-bench` -> `customer:reliquary/terminal-bench-2-1@<sha256>`.
- A sealed set keeps the grader it was sealed with until its env switches; switching an env re-seals its sets
  once, on the new path, after step 3 proved identical rewards. Which sets and when: decided with the set
  owner before each switch (open question 3).

## RL

Agentic RL on a version (step 4 of the agentic customer design) becomes required: an env used for RL cannot
switch before it. Until then RL keeps the old path for that env only.

## What this does not change

The miner protocol, signing, grading in a pristine box, the separation of the agent's box from the grading box,
payment and weights. The isolation of env code becomes stricter for our envs (their hooks leave the gateway).

## Open questions

1. Per env: Harbor or verifiers v1? TMax and NL2Repo need a look at their hooks.
2. TB 3.0 grades in a separate verifier image (`tests/Dockerfile`, `environment_mode = "separate"`): the generic
   entry refuses it. Supporting it is one more image per task in the declaration; needed before TB 3.0.
3. Re-sealing: which catalog sets, in which order, and who signs off.
4. The `customer:` prefix for our own envs: keep it (one id space) or a neutral `env:` prefix with `customer:` as
   an alias. Renaming touches the platform, the hub and the order contracts; keeping it costs nothing but reads
   oddly.
5. Gateway groups: today one group per env sizes capacity per env. With versions, a group may serve several;
   sizing moves to demand per version (`gatewayDemand`), with Cathedral removing most of it.
