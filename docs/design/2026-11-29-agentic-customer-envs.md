# Agentic customer environments: the episode runs in the customer's image

Status: design, step 5 of `2026-11-26-customer-environments-design.md`. Being implemented.

## The constraint

Our agentic environments (DeepSWE, Terminal-Bench, the Harbor tasks) are verifiers v1 packages served on the
sandbox gateways through the verifiers bridge (`reliquary-sandbox` `reliquary_sandbox_verifiers.bridge`). The
bridge imports the package on the gateway: `Task.setup`, `Task.finalize` and `Task.score` run in a scoring process
of the gateway controller, next to the machine's signing key, and only their runtime calls reach the box. The
validator, the order controls and the miners also import the package to resolve a task.

A customer's code runs only in the sandboxes of the order using it (the rule of the customer env design). So a
customer env cannot be bridged: its code must run **inside the box**, and everything outside the box reads frozen
data.

## The shape

One customer version is one image (`registry.reliqua.ai/customer-envs/<account>/<name>@sha256:...`), built from
our base, which holds `verifiers` at `VERIFIERS_COMMIT` and `reliquary.customer_env.episode`, the in-box runner.

**Qualification** (on the reward host, sealed, no network) freezes the version's tasks: the in-box runner's
`declare` op writes one line per task: its key and index, its prompt, and the raw fields of its `TaskData` that the
gateway needs (workdir, resources, timeouts, artifacts, runtime env, `Task.hash`). It is written beside the rows,
create-only, as `tasks.jsonl` in the subnet bucket, with its sha256 in the version's record.

**The gateway** serves every customer version with one generic entry (`reliquary_sandbox_customer`, one reviewed
`env_package`): `sandbox_task(env, split, index)` reads the frozen declaration and returns a `SandboxTask` whose
image is the version's image and whose three hooks only run our runner in the box:

* prepare (agent's box): `python -I -m reliquary.customer_env.episode setup <key>`: `Task.setup` with a local
  runtime, in the box;
* extract (agent's box): `... finalize <key>`, every process stopped, then the declared artifact roots with the
  sandbox's own `archive`, as the bridge does;
* grade (a pristine box of the same image): absent roots cleared, the archive restored (`contained_links`), then
  `... score <key>`, then `stop_processes`; the reward is the last result line the runner wrote on its protocol
  descriptor.

The gateway parses one JSON line and signs the final record as for any env: the validator admits it unchanged
(`episode_admission`, the reward is the final record's). The failure contract is the bridge's: our runner failing
to start, or no result line, is ours (`aborted`) before the agent's state is applied and graded 0
(`grading_failed`) after.

The version is bound by the token's image claim and by `content_sha256`: the sha256 of the frozen declaration line,
which carries the env id and `Task.hash`. Task fingerprints change when a declaration changes.

**Trust.** The score runs in the box with the agent's restored state, as Harbor's `test.sh` already does through the
bridge (it executes the agent's code and reads `reward.txt` after `stop_processes`). The runner reports on its own
descriptor (fd 1 is pointed at stderr before the customer's code loads, as the reward worker does), so what the
customer's code or the agent's prints never reads as the result. Nothing of the customer runs on the gateway.

**Images.** Gateways never pull by themselves. A qualified agentic version is added to the gateways' approved
images: the admin publishes the list of qualified customer images (`reliquary/customer-envs/images.json`, digests
under our registry prefix only), and each gateway pulls those by digest before it reports them in its capacity.
`fleet.pick` then places a session only where the image is.

**The validator, the order controls and the miners** read the frozen `tasks.jsonl` (checked against the record's
sha256), never the package: a `CustomerEpisodeSource` returns the task's image, limits and prompt from it.

**Tasks of one version run in its image.** A task naming another image (Harbor's per-task `docker_image`) is refused
at qualification for now; a Harbor import builds the task's `environment/Dockerfile` into the version's image (one
version per task image).

## Qualification for an agentic version

Steps 1-4 of the single-turn qualification (package, build, start, declare and freeze the prompts), then the
examples: for an agentic version an example's `answer` is a shell script run as the agent in the box (then
finalize and score run as on the gateway); its score must be `expected_score`. A second run in fresh boxes reports
nondeterminism, as for single-turn. Run on a local gateway (`local_gateway`), never on a production one.

## An evaluation on an agentic version

`POST /admin/v1/customer-envs/order-sets` on an agentic version (purpose `eval`) publishes a set of references to
its tasks `[start, end)` (idempotent: the same range is the same set, `cust-<hash>-r<start>-n<count>`) and answers
what the order's episode pins: `env` (package `customer`, version the sha256 of `tasks.jsonl`, split
`<account>/<name>@<sha256>`), `customer` (`env_id`, `tasks_sha256`, `image`) and `sandbox` (env `customer`, the
gateway entry's `env_package`). The order is an eval job on that set, interaction `signed_bridged`, played in the
signed sandbox: the set, the job, the session issuer, the miner and the validator's intake read the version
through `customer_env.episode_source.CustomerEpisodeSource` (`agentic_swe.episode_bridged_source`), never its
package. `RELIQUARY_CUSTOMER_ENV_PACKAGE` pins the gateways' `env_package` where reliquary-sandbox is not installed.

Changing `environment/agentic_swe.py` changes `harness_sha256("signed-bash-v1")`: sealed `signed_episode` sets
(the admin-corridor evaluations) are resealed, as after any reliquary-sandbox pin.

### The renderer and harness an order plays (for the platform)

An order's `episode.renderer` and `episode.harness_spec` follow its base model:

- the order-set answer's `episode` carries `harness_spec` (`{id, version, digest}`) and `sandbox.tools` unless the
  version plays the bash compatibility harness, and `renderer` only when it plays native@1 (env hub
  `agentic_order_set`); a bash or step answer keeps its shape before native@1, with no renderer;
- `GET /admin/v1/models`: each family's `episode` is null (no turn renderer) or
  `{native: {renderer, harness_spec} | null, legacy: {renderer} | null, native_enabled}`
  (`agentic.renderers.family_episode`). `legacy: null` means the base plays native@1 only (Qwen4:
  `reliquary-harness:qwen4@1`, its own chat format); an order on it under any other harness is refused
  (`episode_renderer_needs_native`, `model_plays_native_only`).

On a native-only base every agentic format (Harbor, verifiers, OpenEnv) plays native@1 with the env spec the
gateway builds; a version with a task that builds none is refused, never played under bash. Qwen3.5/3.8 keep the
bash harness on Harbor and verifiers (`customer_env.frozen.NATIVE_FORMATS`). The qwen4 native digest is served
from `agentic.renderers` (`MODULE_FAMILY_DIGESTS`), wired at every import of `agentic_swe`, whose bytes stay sealed.

## Harbor versions

An imported Harbor dataset is a version of files, not code (`customer_env.harbor`): each task's `task.toml`,
instruction, `tests/` and environment are read, never run. On the builder host (`customer_env.harbor_images`)
each distinct image is mirrored (a published `docker_image`) or built (an `environment/Dockerfile`, by content
hash, so identical environments build once) into `registry.reliqua.ai/harbor/`, pinned by digest, and each task
becomes a declaration (`format: "harbor"`: its image, limits, artifacts, collect commands, `tests/` as a gzipped
tar). `POST /admin/v1/customer-envs/harbor-versions` registers the import (the version is the sha256 of its
declarations; its source and license are the dataset's) and qualifies it on a sample of its tasks
(`customer_env.harbor_qualify`): the reference `solution/solve.sh` must grade 1 and an idle agent 0, on at least
90% of the sample. The gateway grades a Harbor task in a pristine box of its image: its tests staged before the
agent's state, `test.sh` run, Harbor's reward files read (reliquary-sandbox `customer_harbor`). The job's
`episode.customer.image` is null: each task's image is in the frozen tasks.

Harbor's two verifier modes and its network plan are served as Harbor runs them:

- `separate`: the grading box gets the agent's collected artifacts (and `/logs/artifacts`). Its image is the
  verifier's own when it has one (`[verifier.environment].docker_image`, else `tests/Dockerfile` built from
  `tests/`: `verifier_image`, mirrored or built like the task's), else a fresh box of the task's image.
- `shared` (the default): the tests read the agent's box as it was left. The gateway carries the agent's whole
  filesystem (every inode changed since its start, and every path for deletions) into the grading box, then
  stages the tests again (`verifier_mode: "shared"`, the Terminal-Bench task's scripts). A process the agent left
  running does not travel: such a task fails qualification.
- A phase asking for the internet (`[environment].network_mode` or `allow_internet`, a phase's `network_mode`)
  is online through the gateway's egress proxy, profile `packages` (an allowlist with package index pins), never
  the open internet; the `customer` gateways and the qualifier's local gateway offer it.

- A health check (`[environment.healthcheck]`, which datasets use as the task's setup) runs in the agent's box
  before the agent, as Harbor runs it (zero retries is one attempt).
- A compose environment that is only Repo2RLEnv's egress guard (the one service `main` sending the hosts serving a
  repo's published fix to nowhere) gets the profile `packages-guarded` (`packages` less PyPI and GitHub) when that
  profile reaches none of the guarded hosts, else no network.
- A variable whose whole value is a template (`${HF_TOKEN}`) is left unset (or set to its literal default): no
  secret reaches a box.

Still refused: a GPU, other compose environments and artifacts of compose services. Datasets without
a reference solution are not imported for the public catalog (qualification cannot check a task is solvable).

## Plan

1. In-box runner (`reliquary.customer_env.episode`): `declare`, `setup`, `finalize`, `score`; the base image ships
   it. Qualification freezes `tasks.jsonl`. (Catalyst) **Done.**
2. The generic gateway entry and the approval of the customer images. (reliquary-sandbox) **Done.** The
   qualifier's `episodes` is the reward host's local gateway (`host --episodes`, `customer_env.local_episodes`;
   the admin uses it with `RELIQUARY_REWARD_HOST_EPISODES=1`). The sync of a version's frozen files and images to
   the `customer` gateway group: **Done** (platform #280, #283: Worker `customer-versions`, `rq-customer-sync`).
3. `CustomerEpisodeSource`, sets, jobs and `customer:` agentic evaluation orders. (Catalyst) **Done**, with the
   platform's evaluation orders on an agentic version (platform #280).
4. RL training orders on an agentic customer version. (Catalyst)
5. Per-task images for Harbor imports (`harbor_images`, #612). **Done.**

Next: one path for our envs too, `2026-11-30-one-agentic-path.md`.
