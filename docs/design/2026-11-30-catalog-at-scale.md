# The public catalog at scale

Status: design, to review. Builds on `2026-11-29-agentic-customer-envs.md` (Harbor versions) and
`2026-11-30-one-agentic-path.md`.

## The problem

The public sources hold far more than we can import the way a customer version is imported today.

| Source (inventory 11-28) | Candidates | License to review | Excluded |
|---|---|---|---|
| HF Harbor datasets | 253 | 139 | 14 |
| HF OpenEnv datasets | 120 | 15 | 3 |
| HF OpenEnv spaces | 774 | 3,877 | 41 |
| Prime verifiers v1 | 63 | 207 | 61 |
| Prime verifiers v0 | 28 | 1,271 | 303 |

Most "license to review" rows declare no license at all. A Harbor dataset is tens to thousands of tasks, and
often one image per task (a repository per task for SWE-like sets).

Today's import does everything before the version exists: every task's image is mirrored or built and pinned,
then a sample of 20 tasks is played on one local gateway, one episode at a time. Measured on the first run
(11-30): see the plan's step 1. Extrapolated to the candidate Harbor datasets,
building every image up front is weeks of builder time and terabytes of registry, most of it for tasks nobody
orders.

## Target

A dataset enters the catalog in minutes, at a cost proportional to its sample, and the rest is paid when it is
used.

### 1. Qualify on the sample, pin every image without building it

A version must still pin every task's image (a version is its frozen content). Pinning does not need the image:

- **Published image** (`docker_image`, most Harbor sets): resolve the upstream manifest digest at import
  (registry API, no pull). The declaration names `registry.reliqua.ai/harbor/<repo>@sha256:<that digest>`: a
  manifest copy (`crane copy` / `skopeo copy`, not pull-tag-push) keeps the digest, so the image our registry
  serves later is byte-identical to the one pinned, whenever it is copied.
- **Built image** (`environment/Dockerfile`, `tests/Dockerfile`): a build is not reproducible, so its digest exists
  only after it. The declaration pins the build context's content hash (`context_sha256`, already computed) and
  the version carries an image map `{context_sha256: digest}`, written by the builder once per context and
  synced with the version's files. The gateway resolves a task's image through the map and refuses a task whose
  context is not built yet (`task_refused`, retried elsewhere): never a different image under the same pin.

Qualification builds or copies only the sample's images (about 20 per dataset). The rest are copied or built:

- in the background, by priority (below), and
- before an order starts on the version: the order waits for its images (the platform's existing hold for
  gateways), or is placed only on tasks whose images are ready.

### 2. Copy, do not pull and push

`mirror` today pulls the image into the builder's Docker, tags it and pushes it: two full transfers and a local
copy. A registry-to-registry manifest copy moves only the missing layers, and layers shared across a dataset
(same base image) move once.

### 3. Play qualification episodes on Cathedral, in parallel

The qualifier's local gateway serializes episodes (one process-wide versions directory). Qualification should use
the same gateways as production: a qualification job is an internal evaluation order of the version's sample,
played on the `customer` gateways (Cathedral boxes, `cathedral_pool`), where 50 boxes start in parallel in about
12 s (measured 11-29) at about $0.01 an hour each. A dataset's 40 episodes then take the length of its longest
episode, not their sum.

### 4. Prioritize, and import on demand

- **Waves by value**: license known and permissive, reference solutions present (no solution: not imported,
  decided 11-30), stars and recency, no GPU, no compose. Wave 1 = the Harbor candidates with solutions.
- **License unknown**: not in the public catalog until reviewed (a batch review, by owner).
- **On demand**: a customer names a dataset; it is imported and qualified like a wave item, first in line.
- **Sync**: a periodic job lists the sources, imports what is new or changed (a new sha = a new version), and
  retires nothing automatically.

## Cost per dataset (to fill with the first run's measurements)

| Step | Today | Target |
|---|---|---|
| Images | every task's, serial (now parallel, `--jobs`) | the sample's; the rest in the background |
| Qualification episodes | 40, serial, one host | 40, parallel, Cathedral |
| Wall time | hours | minutes |

## Plan

1. First run on one host (11-30): openai-math, TB 2.1, TB 3.0, TB Science. Measure build, copy and episode times.
2. Manifest copy for published images (`mirror` without pull); digest resolution at import.
3. The image map for built contexts, its sync to gateways, the gateway's resolution and refusal.
4. Qualification as an internal evaluation order on the `customer` gateways (Cathedral), replacing the local
   gateway for Harbor versions.
5. The catalog account, waves and the periodic sync.

## Open questions

1. The order hold when a version's images are not all ready: wait, or place on the ready tasks only?
2. Background build budget: a cap per day, or build only on the first order?
3. License review: who signs off, and in which batches.
