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

## Plan

1. In-box runner (`reliquary.customer_env.episode`): `declare`, `setup`, `finalize`, `score`; the base image ships
   it. Qualification freezes `tasks.jsonl`. (Catalyst)
2. The generic gateway entry and the customer image pull. (reliquary-sandbox)
3. `CustomerEpisodeSource` on the validator side, sessions for customer episodes, and `customer:` agentic
   evaluation orders (`eval/sets.py`, `corpus/job.py`, `admin/service.py`). (Catalyst)
4. RL training orders on an agentic customer version. (Catalyst)
5. Per-task images for Harbor imports. (builder)
