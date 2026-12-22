# Managed LoRA RL loops: run and operate

`reliquary rl lora-loops` runs one loop process (`python -m reliquary.lora_rl.loop`) per managed LoRA RL order,
beside the order control on ctrl-01, from the order-control image (`docker/Dockerfile.order-control`, which
carries `tinker==0.42.0`, `tinker-cookbook==0.8.0` and `chz==0.4.0`). Code: `reliquary/lora_rl/supervisor.py`.

Every 15 s it:

1. lists the active managed orders (`GET /admin/v1/training/lora`) and starts the loops missing, each from
   `<state>/<task>/spec.json`;
2. publishes each loop's metrics (training outputs, `train/...`);
3. reads the loops that exited;
4. writes each order's status (`rl/<task>/loop.json`) and the runner's own (`rl/lora-loops/status.json`) to the
   public bucket.

A loop that exits 0 is done (its `final` is saved); exit 3 is done with `reason: final_save_failed`. Any other
exit is restarted after 30 s, doubling to 600 s, once the order's gateway answers `/api/v1/healthz`; until then
the order is `waiting_gateway` and nothing counts against it. The restarted loop resumes from the last record of
its `checkpoints.jsonl`. Only a failed restart counts toward the give-up: an attempt that exits in error, with
the gateway up, without moving the run on (a metrics row past the highest batch logged before it, or a new
checkpoint record; re-doing the batches after the checkpoint is not progress). Three within an hour set `gave_up` (`reason: restarts`)
and the order is not restarted again. A pod loss followed by a resume is not a failure. Each exit opens an outage,
closed by the next attempt's first metrics row, and credits the sampled tokens past the resumed checkpoint as
`replayed_tokens`.

A live loop's gateway is probed too. The SDK retries a lost pod's requests for up to 2 h, so a loop whose gateway
has not answered for 30 s gets SIGTERM (SIGKILL 60 s later), its outage open from the first failed probe; that
exit is never counted as a failed restart.

Each loop keeps its last 3 periodic saves and `final`, and deletes the older ones through its gateway (which
removes the market's copy first). The market evicts any periodic save past the newest 4 of a managed order (what a
lost pod saved cannot be deleted through its replacement), and the delivery lists only `final` and the newest 3.
The derivation against the market's per-order caps is in `reliquary/tinker_market/checkpoints.py`.

## Managed training outputs

Roll out the same order-control build to the admin reader and the LoRA supervisor.
Preserve the persistent loop state volume. The loop writes scalars into the cookbook
log, the supervisor publishes the bounded history, and the admin serves it through
`GET /admin/v1/training/{task_id}/outputs`. The client does not need a W&B binding.

- The async training axis is `training_client/step`. The sync axis is `progress/batch`.
  General `step` rows may contain costs or evaluations. A fresh first update at a
  recorded save can supersede an abandoned tail. A shorter log alone cannot.
- Completion tokens are actions across all trained turns. Throughput divides this
  count by elapsed time between successive completed updates in the same process.
  It is absent on the first update. Wait includes logging and scheduling before the
  next batch enters training. Compute and save times come from cookbook spans.
- Group counts cover groups handed to training and constant-reward groups discarded
  between update starts. Asynchronous prefetch can put these counts in different
  batches. Correctness and nonzero reward have separate series. Loss and gradient
  norm appear only when supplied by the backend.
- `training_configuration` reports allowlisted numeric settings with the original
  observation time and step. Different environment caps have no single global value.
  The last 128 `adapter_saves` report only the next batch and the final flag.
  These are historical events. Only the delivery manifest authorizes downloads.

Check one pilot order through the signed admin client. Compare two consecutive
optimizer steps against the local log, confirm a nonzero duration, check the
measured recipe against the running process, and confirm the last save after
training stops. Keep service keys, raw logs, prompts and storage paths private.

## Before the first start

- `RELIQUARY_LORA_LOOP_KEY_SECRET`: at least 32 bytes (`python -c 'import secrets; print(secrets.token_hex(32))'`),
  **the same value the markets have** (`reliquary rl supervise` and the markets it starts read it to list the loop
  key's digest in each pod's gateway config). A different value means every loop is refused by its gateway and
  gives up within minutes. Unset or shorter, the supervisor starts no loop and publishes `available: false` with
  its `reason` in the runner status; the admin then answers 503 `loop_runner_unavailable` to `/training/lora/check`
  and to managed creates, so the platform rents no pod. A market started for a managed order without the secret
  exits at start (`... is a managed LoRA RL order but RELIQUARY_LORA_LOOP_KEY_SECRET is unset`).
- **Check the secret is the same on both sides** before the first managed order, and after any change of either
  container. Each prints a 16-hex fingerprint of its secret (not the secret):

  ```bash
  docker exec <the RL supervisor container> python -m reliquary.lora_rl.keys
  docker exec lora-loops python -m reliquary.lora_rl.keys
  ```

  The two lines must be identical. At runtime, `lora-loops` publishes its fingerprint as `key_fingerprint` in
  `rl/lora-loops/status.json`, and each managed order's market compares it with its own at start and logs
  `RELIQUARY_LORA_LOOP_KEY_SECRET differs between this market and lora-loops` (ERROR) on a mismatch.
- From the order-control container's env file: `RELIQUARY_ADMIN_SECRET` (the admin's) and the public bucket's
  `R2_PUBLIC_ENDPOINT`, `R2_PUBLIC_ACCESS_KEY_ID`, `R2_PUBLIC_SECRET_ACCESS_KEY` (and `R2_PUBLIC_BUCKET` if not
  `reliquary-public`). Check they are there; add a missing one with `-e`. Without the admin secret the supervisor
  exits at start. `RELIQUARY_ADMIN_URL` defaults to `http://127.0.0.1:8790` (host network).
- `--limit` (default 4) must equal the admin's `RELIQUARY_LORA_LOOP_LIMIT`: the admin admits that many managed
  orders, the supervisor runs that many loops. Check both: `docker inspect <admin container> | grep
  RELIQUARY_LORA_LOOP_LIMIT` and the `limit` in `rl/lora-loops/status.json`.
- The admin needs the public bucket's credentials too (`R2_PUBLIC_ENDPOINT`, `R2_PUBLIC_ACCESS_KEY_ID`,
  `R2_PUBLIC_SECRET_ACCESS_KEY`): it reads the runner status and each order's `loop.json` there. Without them every
  managed quote answers 503 `loop_runner_unavailable` and a managed order's `/spend` answers 503
  `loop_status_unreadable`, so its bill never finalises. Check: `docker inspect <admin container> | grep
  R2_PUBLIC_`.
- `sudo install -d -m 0700 /var/lib/reliquary/lora-loops`: the state survives a container swap, and a restarted
  loop resumes from it.

## Grader sidecar (code environments)

A code environment's reward goes to the grading service on `GRADER_SOCKET_PATH`
(`/tmp/reliquary-grader.sock` in the loop's container). The runner status reports `grader_socket: true` when that
file exists, and the admin refuses a mix with a sandbox-graded environment otherwise
(`environment_grader_unavailable`). When the code environments are offered, run the sidecar from the same image,
its socket in a host directory that the loops container mounts as its `/tmp` (a directory, not the socket file, so
a restarted sidecar's new socket is seen):

```bash
sudo install -d -m 0770 /run/reliquary-grader-lora
docker run -d --name lora-grader --restart unless-stopped --init --privileged --cgroupns host \
  --network none -v /run/reliquary-grader-lora:/run/reliquary-grader-lora --entrypoint python \
  <order-control image> -m reliquary.environment.grader.server --use-runsc \
  --socket /run/reliquary-grader-lora/reliquary-grader.sock --pool-size 16 --metrics-port 0
```

and add `-v /run/reliquary-grader-lora:/tmp` to the `docker run` below. The loops' other temporary files then
live in that host directory too.

## The env registry (mandatory)

Every host of the managed path serves the env registry: the admin (it checks and creates managed mixes) and the loop
host (it grades). On each, keep the served catalog current and point the services at it:

```bash
RELIQUARY_REGISTRY_SIGNER=<snapshot signer ss58> RELIQUARY_REGISTRY_MODE=serve \
  reliquary registry sync --state-dir /var/lib/reliquary/registry --packages /var/lib/reliquary/registry/packages
# then, for the admin and `reliquary rl lora-loops`:
RELIQUARY_ENV_CATALOG_FILE=/var/lib/reliquary/registry/env-catalog.json
```

There is no fallback to the image's code catalog (`reliquary/environment/native_versions.py`):

| Where | File unset, missing or unreadable | Catalog env the registry does not serve |
|---|---|---|
| admin (`/training/lora/check`, `POST /training/lora` managed) | 503 `registry_unavailable` | 422 `environment_not_in_registry` |
| loop supervisor | no loop starts; runner status `available: false`, reason `registry_unavailable` (the admin then answers 503 `loop_runner_unavailable`) | the order is not started, its status reason `environment_not_in_registry`, retried each tick |
| loop process | exits (`RegistryUnavailable`) | exits (`NotInRegistry`) |

Customer versions (`customer:<account>/...`) are the env hub's and need no catalog entry; the file is still required.
A managed order's row names each catalog env's native version (`version`); the loop grades a single-turn env with the
registry's served spec (with `--packages`, pinned grader packages are installed next to the image). When a later
snapshot serves another version, the loop grades with the served one and logs it.

## Agentic versions (sandbox episodes)

A native agentic env (`reliquary-swe`, `reliquary-terminal`) is ordered under its catalog name with `max_turns`.
The admin builds its block from an operator-reviewed template (`python -m reliquary.environment.bridged_episode
describe`): `RELIQUARY_LORA_EPISODE_TEMPLATES` names a JSON file `{catalog env: block}` on the admin; an env
without a template is refused (`environment_not_trainable`). Its package must be installed on the loop host at the
template's `env_package`. Suites do not play on the managed loop.

A managed order may train on an agentic customer version (`kind: agentic`, given its `max_turns`). Its loop plays
the episodes itself (`reliquary/lora_rl/agentic_rl.py`): each turn is a sample through the order's gateway, the
tools run in sandbox sessions the loop opens under the orchestrator's key, stored under
`reliquary/sandbox/lora-loop-sessions/<task>/`. All agentic loops of the host share
`RELIQUARY_LOOP_SESSIONS_MAX` live sessions (default 96): the supervisor writes each running loop's share to
`<state>/<task>/sessions.json`, at most its need (2 x `groups_per_batch` x `group_size`). An episode plays at most
2700 s (its first turn must still be in the gateway's sample registry when it trains). An episode that spends its
budget, fills the base's context or hits that cap scores 0; one that errors or gets no session is left out of its
group, and a group with fewer than 2 such good episodes is dropped.

The container needs what the base market's orchestrator needs: `RELIQUARY_SANDBOX_VALIDATOR_KEY_FILE` (and
`_KEY_ID`; the key file mounted read-only), the R2 credentials of the sandbox store and machine directory, and
`reliquary-sandbox`, `reliquary-harness` and `reliquary-envhub` installed (the hub serves a version's tasks). The
order's base needs a turn renderer in the models registry (Qwen4 has none yet: refused `model_no_turn_renderer`).
The runner status says `sandbox: true` only when the key is set and the three packages are installed; otherwise
the admin refuses agentic mixes (`environment_sandbox_unavailable`) and single-turn orders are unaffected. Check:
`sandbox` in `rl/lora-loops/status.json`. The loop logs `agentic env <name>: <n> tasks, ...` at start and `no
session for ...` when the fleet refuses it.

## Run

Build the env file from the running order-control container, as the swap scripts do, then start the supervisor:

```bash
CONTROL=<the running batch-order-control-* container>
IMAGE=<order-control image, by the digest checked before the switch>
sudo python3 - "$CONTROL" <<'PY'
import json, os, subprocess, sys
c = json.loads(subprocess.check_output(["docker", "inspect", sys.argv[1]]))[0]
fd = os.open("/root/lora-loops.env", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
with os.fdopen(fd, "w") as f:
    f.write("".join(e + "\n" for e in c["Config"]["Env"] if not e.startswith("RELIQUARY_LORA_LOOP_KEY_SECRET=")))
PY
read -rs RELIQUARY_LORA_LOOP_KEY_SECRET   # the markets' value
export RELIQUARY_LORA_LOOP_KEY_SECRET
sudo -E docker run -d --name lora-loops --network host --restart unless-stopped \
  --ulimit nofile=65536:65536 --env-file /root/lora-loops.env -e RELIQUARY_LORA_LOOP_KEY_SECRET \
  -v /var/lib/reliquary/lora-loops:/var/lib/reliquary/lora-loops \
  --entrypoint reliquary "$IMAGE" rl lora-loops --state-dir /var/lib/reliquary/lora-loops
sudo shred -u /root/lora-loops.env
```

Mount the registry state directory read-only and name its catalog (mandatory, see above): add
`-v /var/lib/reliquary/registry:/var/lib/reliquary/registry:ro -e RELIQUARY_ENV_CATALOG_FILE=/var/lib/reliquary/registry/env-catalog.json`
(drop any other `RELIQUARY_ENV_CATALOG_FILE` the copied env file holds). With `--packages`, the pinned packages
directory is under it.
Add `-v /run/reliquary-grader-lora:/tmp` when the grader sidecar runs. One supervisor per state directory: a
second one exits on `supervisor.lock`.

Check it: `rl/lora-loops/status.json` in the public bucket is rewritten every 15 s
(`{"available": true, "grader_socket": ..., "sandbox": ..., "running": n, "limit": 4, "key_fingerprint": "...", "written_at": ...}`);
the admin treats a status older than 120 s as no runner. `"available": false, "reason": "registry_unavailable"`: the
catalog file is unset or unreadable on this host.

Swapping the image: stop the container (`docker stop -t 90 lora-loops`; the loops are its children and end with
it) and start it again on the new image. The loops restart from their last checkpoint; the published restarts,
failures, outages and replay credit are read back from the bucket, and each loop that was `running` is credited
a restart, its replayed tokens and an outage from its status's last write. So the pod time of a `lora-loops` stop
(a swap, or the service down) is an outage: it is not billed.

Each retained optimizer observation may carry `parameters`, the numeric settings
from that update. The exporter applies the same allowlist at capture, replay
and read time. A missing setting stays unknown even if the latest configuration
reports it. A saved adapter batch and a measured update have separate clocks.

## Operate

- **Logs.** The supervisor: `docker logs lora-loops`. Each loop's output: `/var/lib/reliquary/lora-loops/<task>.log`
  (appended across restarts). The cookbook's own log, `metrics.jsonl`, `checkpoints.jsonl` and `spec.json`
  (mode 0600: it carries the admin secret; the loop key is never on disk, only in the loop's `TINKER_API_KEY`):
  `/var/lib/reliquary/lora-loops/<task>/`.
- **Status of one order.** `rl/<task>/loop.json`: `state` (`starting`, `running`, `waiting_gateway`, `stopping`,
  `done`, `gave_up`), `step`, `restarts`, `failures`, `outages` (an open one is published up to now),
  `replayed_tokens`, `reason`.
- **Stop one loop cleanly.** Request the order's stop; the loop reads it between steps, saves `final` and exits 0:

  ```bash
  docker exec lora-loops python -c 'import os; from reliquary.eval.operator import AdminClient; \
  print(AdminClient(os.environ.get("RELIQUARY_ADMIN_URL", "http://127.0.0.1:8790"), \
  os.environ["RELIQUARY_ADMIN_SECRET"].encode()).json("POST", "/admin/v1/training/<task>/loop-stop"))'
  ```

  A loop not running when the stop is requested (not started yet, or waiting to restart) is never started: it
  ends `done` with reason `stopped_before_start`.
  A retired order leaves `GET /training/lora`: its loop gets SIGTERM, then SIGKILL after 60 s.
- **A loop that gave up** stays `gave_up` while its order is listed, also across supervisor restarts. Read its
  `<task>.log`; the platform ends the order.
