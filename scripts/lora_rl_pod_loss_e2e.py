"""Manual end-to-end test: a managed LoRA RL order loses its pod mid-run and resumes.

Run by an operator after the deploy (plan 2026-12-15-managed-lora-rl, Task E1). It places a real order (one
Lium H200 for up to 3 h, plus the miners' tokens), waits for step 12 (the save at step 10 exists), destroys the order's pod through
the Lium API, waits for the loop to resume on the replacement pod, then checks continuity and billing:

    python scripts/lora_rl_pod_loss_e2e.py place
    python scripts/lora_rl_pod_loss_e2e.py wait-step 12 --order <id>
    python scripts/lora_rl_pod_loss_e2e.py kill-pod --order <id>   [--pod-id <lium pod id>]
    python scripts/lora_rl_pod_loss_e2e.py wait-resume --order <id> [--pod-ssh 'ssh root@<ip> -p <port>']
    python scripts/lora_rl_pod_loss_e2e.py verify --order <id>      [--pod-ssh ...]

Each subcommand prints ``PASS`` or ``FAIL <reason>`` as its last line and exits 0 or 1. State is kept in
``./e2e-<order>.json`` (``--state-dir``). Progress goes to stderr.

Where each fact comes from:
- the order (``progress``, ``status``, delivery ``checkpoint``): the platform API, ``Authorization: Bearer``
  from ``--api-key-file`` (an ``orders:write`` key);
- the loop status (``rl/<task>/loop.json``): the public bucket, credentials in ``--r2-public-env``;
- the loop block (``restarts``, ``failures``) and the spend (``dead``, ``unbilled_tokens``): the subnet admin
  (``--admin-url``, signed with ``RELIQUARY_ADMIN_SECRET`` from the environment). It listens on ctrl-01's
  127.0.0.1:8790: run this script on ctrl-01, or tunnel it (``ssh -N -L 8790:127.0.0.1:8790 ctrl-01``);
- ``checkpoints.jsonl`` and ``metrics.jsonl`` of the loop: ``<loops-dir>/<task>/`` on ctrl-01 over ``--ctrl-ssh``
  (read with ``sudo -n``: the directory is 0700). ``metrics.jsonl`` is the loop's own log: the bucket's
  ``metrics.json`` keeps one row per step and does not re-publish the steps a resume re-does;
- the checkpoint index (``reliquary/tinker-checkpoints/<task>/index.json``, private bucket): read on ctrl-01
  inside ``--index-container`` (its ``R2_*`` variables) with ``reliquary.tinker_market.checkpoints``;
- the replacement gateway's log (``--gateway-log``): on the pod over ``--pod-ssh``.

The pod: the platform keeps the order's Lium pod in D1 (``rl_trainer_pods.provider_pod_id``); no API route
shows it. ``kill-pod`` looks for it in the Lium pod listing (a ``<prefix>rt-<20 hex>`` pod on the order's
quoted executor); when that is not exactly one pod, pass ``--pod-id``, read from the platform repo with

    pnpm exec wrangler d1 execute reliquary-platform --remote --command \\
      "SELECT id, provider_pod_id, host, executor_id, ready_at, ended_at, end_reason FROM rl_trainer_pods \\
       WHERE order_id = '<order id>' ORDER BY inserted_at"

The replacement pod's ssh command is the ``ssh_connect_cmd`` of its Lium pod (``wait-resume`` prints the
candidates); pass it as ``--pod-ssh``.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

# Task E1's order, verbatim.
MODEL = "Qwen/Qwen3.5-9B"
ENVIRONMENTS = [{"name": "reliquary_dapo_math_v1", "share_bps": 10000}]
TRAINING = {"groups_per_batch": 8, "max_completion_tokens": 1024}
DEADLINE_HOURS = 3
MAX_TOKENS = 20_000_000
GPU_FAMILY = "H200"
WAIT_STEP = 12

KL_KEY = "optim/kl_sample_train_v1"     # the cookbook's metric the loop publishes as train/kl
BATCH_KEY = "progress/batch"
KL_FACTOR = 3.0
KL_WINDOW = 5
DEAD_SPAN_WINDOW_S = 120.0
SPLIT = "--e2e-split--"
TERMINAL_ORDER = ("completed", "failed", "cancelled")
LIUM_TERMINAL = {"FAILED", "STOPPED", "ERROR", "TERMINATED", "DELETED", "REMOVED", "CANCELLED"}
TRAINER_POD_NAME = re.compile(r"rt-[0-9a-f]{20}$")
# miles/tinker/restore.py and miles/tinker/core/service.py
RESTORED_RE = re.compile(r"restored (tinker://\S+) commit=([0-9a-f]{16}) sha256=(\S+)")
LOAD_STATE_RE = re.compile(r"load_state (tinker://\S+) load_optimizer=(True|False)")

INDEX_SCRIPT = (
    "import json, os, sys\n"
    "from reliquary.rl_orders.pod_delivery import private_client\n"
    "from reliquary.tinker_market.checkpoints import OrderCheckpoints\n"
    "print(json.dumps(OrderCheckpoints(private_client(), os.getenv('R2_BUCKET_ID', 'reliquary'), sys.argv[1]).index()))\n"
)


class Fail(Exception):
    """A check failed: its reason ends the subcommand as ``FAIL <reason>``."""


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", file=sys.stderr, flush=True)


# -- pure helpers (unit-tested) ------------------------------------------------------------------------------------

def parse_jsonl(text: str) -> list[dict]:
    out = []
    for line in text.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            out.append(row)
    return out


def metric_rows(rows: Iterable[Mapping]) -> list[dict]:
    """The training rows of ``metrics.jsonl`` (as the supervisor counts them)."""
    # This script also runs standalone on the operator's machine.
    result = []
    for row in rows:
        batch = row.get(BATCH_KEY, row.get("training_client/step"))
        if isinstance(batch, (int, float)) and not isinstance(batch, bool) and 0 <= batch <= 2**53 - 1 and int(batch) == batch:
            result.append({**row, BATCH_KEY: int(batch)})
    return result


def resumable_records(records: Iterable[Mapping]) -> list[dict]:
    """``checkpoints.jsonl`` records a resume can start from (the cookbook's: those with a ``state_path``)."""
    return [dict(r) for r in records if r.get("state_path")]


def parse_tinker_path(path: str) -> tuple[str, str, str]:
    parts = path.removeprefix("tinker://").split("/") if path.startswith("tinker://") else []
    if len(parts) != 3 or not all(parts):
        raise ValueError(f"not a tinker path: {path!r}")
    return parts[0], parts[1], parts[2]


def parse_restored(line: str) -> dict | None:
    """``restored <path> commit=<id> sha256=<name>:<hex>,...`` -> ``{path, commit, sha256: {name: hex}}``."""
    match = RESTORED_RE.search(line)
    if not match:
        return None
    hashes = {}
    for item in match.group(3).split(","):
        name, sep, digest = item.rpartition(":")
        if not sep or not name or not re.fullmatch(r"[0-9a-f]{64}", digest):
            return None
        hashes[name] = digest
    return {"path": match.group(1), "commit": match.group(2), "sha256": hashes}


def parse_load_state(line: str) -> dict | None:
    """``load_state <path> load_optimizer=<bool>`` -> ``{path, load_optimizer}``."""
    match = LOAD_STATE_RE.search(line)
    return None if not match else {"path": match.group(1), "load_optimizer": match.group(2) == "True"}


def gateway_lines(log_text: str, state_path: str) -> dict:
    """The last ``restored`` and ``load_state`` lines of ``state_path`` in a gateway log (None when absent)."""
    found: dict[str, Any] = {"restored": None, "load_state": None}
    for line in log_text.splitlines():
        restored = parse_restored(line)
        if restored and restored["path"] == state_path:
            found["restored"] = restored
        loaded = parse_load_state(line)
        if loaded and loaded["path"] == state_path:
            found["load_state"] = loaded
    return found


def index_entry(index: Mapping, state_path: str) -> dict | None:
    """The private index's entry of ``state_path`` (``models[<model_id>]["<kind>/<name>"]``)."""
    model_id, kind, name = parse_tinker_path(state_path)
    entry = ((index.get("models") or {}).get(model_id) or {}).get(f"{kind}/{name}")
    return dict(entry) if isinstance(entry, Mapping) else None


def index_hashes(entry: Mapping) -> dict[str, str]:
    return {f["name"]: f["sha256"] for f in entry.get("files", [])}


def check_hashes(restored: Mapping[str, str], indexed: Mapping[str, str]) -> str | None:
    """None when the restored files are exactly the indexed ones with the same sha256, else why not."""
    if not indexed:
        return "the index lists no file"
    missing = sorted(set(indexed) - set(restored))
    extra = sorted(set(restored) - set(indexed))
    wrong = sorted(n for n in set(restored) & set(indexed) if restored[n] != indexed[n])
    if missing or extra or wrong:
        return f"restored files differ from the index (missing {missing}, extra {extra}, sha256 differs {wrong})"
    return None


def last_record_before(records: Sequence[Mapping], step_at_kill: int) -> dict | None:
    """The last resumable record whose ``batch`` is at most ``step_at_kill`` (the save a resume starts from)."""
    usable = [r for r in resumable_records(records) if isinstance(r.get("batch"), int) and r["batch"] <= step_at_kill]
    return usable[-1] if usable else None


def rows_after_kill(rows: Sequence[Mapping], rows_at_kill: int, checkpoint_batch: int, rewound: bool) -> int:
    """Index of the first post-kill row. A resume that rewinds ``metrics.jsonl`` (the old file kept as
    ``metrics.jsonl.pre_resume_<batch>``) keeps only the rows before the checkpoint's batch."""
    if not rewound:
        return rows_at_kill
    return sum(1 for r in metric_rows(rows) if int(r[BATCH_KEY]) < checkpoint_batch)


def check_step_continuity(rows: Sequence[Mapping], rows_at_kill: int, checkpoint_batch: int) -> str | None:
    """The first metrics row after the kill is the checkpoint's batch (the resume re-does from there)."""
    after = metric_rows(rows)[rows_at_kill:]
    if not after:
        return "no metrics row after the kill"
    first = int(after[0][BATCH_KEY])
    if first != checkpoint_batch:
        return f"first step after the kill is {first}, the checkpoint's batch is {checkpoint_batch}"
    return None


def check_kl(first_kl: float | None, before: Sequence[float], factor: float = KL_FACTOR,
             window: int = KL_WINDOW) -> str | None:
    """``first_kl`` within ``factor`` x of the median of the last ``window`` values before the kill, both ways."""
    if first_kl is None:
        return f"the first resumed step has no {KL_KEY}"
    values = [float(v) for v in before if v is not None][-window:]
    if len(values) < window:
        return f"only {len(values)} {KL_KEY} values before the kill, {window} needed"
    median = statistics.median(values)
    if median <= 0:
        return None if first_kl <= 0 else f"kl median before the kill is {median}, first resumed kl {first_kl}"
    if not (median / factor <= first_kl <= median * factor):
        return f"first resumed kl {first_kl:.3g} is outside {factor:g}x of the median {median:.3g}"
    return None


def kl_values(rows: Iterable[Mapping]) -> list[float | None]:
    return [None if r.get(KL_KEY) is None else float(r[KL_KEY]) for r in rows]


def dead_span_near(dead: Iterable[Sequence[float]], t_kill: float,
                   window: float = DEAD_SPAN_WINDOW_S) -> list[float] | None:
    """The first ``dead`` span starting within ``window`` seconds of ``t_kill``, else None."""
    for span in dead or ():
        if len(span) == 2 and abs(float(span[0]) - t_kill) <= window:
            return [float(span[0]), float(span[1])]
    return None


def ssh_argv(spec: str) -> list[str]:
    """``ctrl-01`` -> ``ssh ctrl-01``; a full ssh command (Lium's ``ssh_connect_cmd``) is kept as given."""
    words = shlex.split(spec)
    if not words:
        raise ValueError("empty ssh target")
    if words[0] != "ssh":
        words = ["ssh", *words]
    argv = [words[0], "-o", "BatchMode=yes", "-o", "ConnectTimeout=20"]
    if len(words) > 2:
        # a Lium pod: a fresh host key on every rent
        argv += ["-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null"]
    return [*argv, *words[1:]]


def offer_candidates(page: Mapping, gpu_count: int = 1) -> list[str]:
    """``lium:<node>:<count>`` ids of the non-spot Lium offers of a ``/api/v1/compute/offers`` page."""
    out = []
    for offer in page.get("data", []):
        tier, mode = str(offer.get("tier", "")).lower(), str(offer.get("pricing_mode", "")).lower()
        node = offer.get("provider_offer_id")
        if offer.get("provider") != "lium" or "spot" in tier or mode == "spot" or not node:
            continue
        candidate = f"lium:{node}:{gpu_count}"
        if candidate not in out:
            out.append(candidate)
    return out


def lium_pods(body: Any) -> list[dict]:
    if isinstance(body, list):
        return [p for p in body if isinstance(p, dict)]
    if isinstance(body, dict):
        for key in ("pods", "items", "results", "data"):
            if isinstance(body.get(key), list):
                return [p for p in body[key] if isinstance(p, dict)]
    return []


def pod_executor(pod: Mapping) -> str | None:
    executor = pod.get("executor") if isinstance(pod.get("executor"), dict) else {}
    return pod.get("executor_id") or executor.get("id")


def trainer_pods(pods: Iterable[Mapping], executor_id: str | None = None,
                 exclude: Iterable[str] = ()) -> list[dict]:
    """Live RL trainer pods (``<prefix>rt-<20 hex>``), on ``executor_id`` when given."""
    skip = set(exclude)
    out = []
    for pod in pods:
        name = str(pod.get("pod_name") or pod.get("name") or "")
        status = str(pod.get("status") or pod.get("state") or "").upper()
        pod_id = str(pod.get("id") or pod.get("pod_id") or "")
        if (not TRAINER_POD_NAME.search(name) or status in LIUM_TERMINAL or not pod_id or pod_id in skip
                or (executor_id is not None and pod_executor(pod) != executor_id)):
            continue
        out.append({"id": pod_id, "name": name, "status": status, "executor_id": pod_executor(pod),
                    "ssh": pod.get("ssh_connect_cmd")})
    return out


def offer_executor(offer_id: str) -> str | None:
    match = re.fullmatch(r"lium:([0-9a-f-]{36})(?::\d+)?", offer_id or "")
    return match.group(1) if match else None


# -- clients -------------------------------------------------------------------------------------------------------

def http_json(method: str, url: str, *, headers: Mapping[str, str] | None = None, body: Any = None,
              ok: Sequence[int] = (200, 201, 202), timeout: float = 60.0) -> tuple[int, Any]:
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, method=method, headers={
        "Accept": "application/json", "User-Agent": "reliquary-e2e", **({"Content-Type": "application/json"}
                                                                         if data is not None else {}),
        **(headers or {})})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            status, raw = reply.status, reply.read()
    except urllib.error.HTTPError as error:
        status, raw = error.code, error.read()
    try:
        parsed = json.loads(raw) if raw else None
    except ValueError:
        parsed = raw[:300].decode(errors="replace")
    if status not in ok:
        raise Fail(f"{method} {url.split('?')[0]} answered {status}: {error_text(parsed)}")
    return status, parsed


def error_text(body: Any) -> str:
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict):
            return f"{error.get('code')}: {error.get('message')}"
        if "detail" in body:
            return str(body["detail"])
    return str(body)[:300]


class Platform:
    def __init__(self, base: str, key: str) -> None:
        self.base, self.headers = base.rstrip("/"), {"Authorization": f"Bearer {key}"}

    def get(self, path: str) -> Any:
        return http_json("GET", self.base + path, headers=self.headers)[1]

    def post(self, path: str, body: Any, headers: Mapping[str, str] | None = None,
             ok: Sequence[int] = (200, 201, 202)) -> tuple[int, Any]:
        return http_json("POST", self.base + path, headers={**self.headers, **(headers or {})}, body=body, ok=ok)

    def order(self, order_id: str) -> dict:
        return self.get(f"/api/v1/rl-orders/{order_id}")


class Admin:
    """The subnet admin, signed as ``reliquary.eval.operator.AdminClient`` does."""

    def __init__(self, base: str, secret: str | None) -> None:
        self.base, self.secret = base.rstrip("/"), secret

    def get(self, path: str) -> Any:
        if not self.secret:
            raise Fail("RELIQUARY_ADMIN_SECRET is not set")
        root = str(Path(__file__).resolve().parents[1])
        if root not in sys.path:
            sys.path.insert(0, root)
        import secrets as _secrets

        from reliquary.admin.auth import NONCE_HEADER, SIGNATURE_HEADER, TIMESTAMP_HEADER, sign_request

        stamp, nonce = str(int(time.time())), _secrets.token_hex(16)
        headers = {TIMESTAMP_HEADER: stamp, NONCE_HEADER: nonce,
                   SIGNATURE_HEADER: sign_request(self.secret.encode(), stamp, nonce, "GET", path, b"")}
        return http_json("GET", self.base + path, headers=headers)[1]


class Lium:
    def __init__(self, base: str, key: str) -> None:
        self.base, self.headers = base.rstrip("/"), {"X-API-KEY": key}

    def pods(self) -> list[dict]:
        return lium_pods(http_json("GET", self.base + "/pods", headers=self.headers)[1])

    def destroy(self, pod_id: str) -> None:
        http_json("DELETE", f"{self.base}/pods/{pod_id}", headers=self.headers, ok=(200, 202, 204, 404))


def read_env_file(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            out[key.strip().removeprefix("export ").strip()] = value.strip().strip("'\"")
    return out


def public_get(env_path: Path, key: str) -> Any | None:
    """A JSON object of the public bucket (``R2_PUBLIC_*``), None when absent."""
    import boto3
    from botocore.exceptions import ClientError

    env = read_env_file(env_path)
    client = boto3.client("s3", endpoint_url=env["R2_PUBLIC_ENDPOINT"], region_name=env.get("R2_REGION", "auto"),
                          aws_access_key_id=env["R2_PUBLIC_ACCESS_KEY_ID"],
                          aws_secret_access_key=env["R2_PUBLIC_SECRET_ACCESS_KEY"])
    try:
        body = client.get_object(Bucket=env.get("R2_PUBLIC_BUCKET", "reliquary-public"), Key=key)["Body"].read()
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") in ("NoSuchKey", "404"):
            return None
        raise
    return json.loads(body)


def ssh_run(target: str, command: Sequence[str], timeout: float = 120.0) -> str:
    argv = [*ssh_argv(target), shlex.join(command)]
    try:
        done = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired as error:
        raise Fail(f"ssh {target}: timed out") from error
    if done.returncode != 0:
        raise Fail(f"ssh {target} {command[0]}...: exit {done.returncode}: {done.stderr.strip()[:300]}")
    return done.stdout


# -- state ---------------------------------------------------------------------------------------------------------

def state_path(args, order_id: str) -> Path:
    return Path(args.state_dir) / f"e2e-{order_id}.json"


def load_state(args) -> dict:
    order_id = args.order
    if not order_id:
        found = sorted(Path(args.state_dir).glob("e2e-*.json"))
        if len(found) != 1:
            raise Fail(f"pass --order: {len(found)} e2e-*.json in {args.state_dir}")
        order_id = found[0].stem.removeprefix("e2e-")
    path = state_path(args, order_id)
    if not path.exists():
        raise Fail(f"no state file {path}")
    return json.loads(path.read_text())


def save_state(args, state: dict) -> None:
    path = state_path(args, state["order_id"])
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def clients(args) -> tuple[Platform, Admin]:
    key = Path(args.api_key_file).expanduser().read_text().strip()
    return Platform(args.api_url, key), Admin(args.admin_url, os.environ.get("RELIQUARY_ADMIN_SECRET"))


def lium(args) -> Lium:
    return Lium(args.lium_url, Path(args.lium_key_file).expanduser().read_text().strip())


def task_of(platform: Platform, state: dict) -> str:
    if state.get("task_id"):
        return state["task_id"]
    task = platform.order(state["order_id"]).get("task_id")
    if not task:
        raise Fail("the order has no subnet task yet")
    state["task_id"] = task
    return task


def loop_doc(args, task: str) -> dict | None:
    return public_get(Path(args.r2_public_env).expanduser(), f"rl/{task}/loop.json")


def loop_files(args, task: str) -> tuple[list[dict], list[dict]]:
    """``checkpoints.jsonl`` records and ``metrics.jsonl`` rows of the loop, read on ctrl-01."""
    base = f"{args.loops_dir.rstrip('/')}/{task}"
    text = ssh_run(args.ctrl_ssh, ["sudo", "-n", "sh", "-c",
                                   f"cat {shlex.quote(base + '/checkpoints.jsonl')} 2>/dev/null; echo {SPLIT}; "
                                   f"cat {shlex.quote(base + '/metrics.jsonl')}"])
    checkpoints, _, metrics = text.partition(SPLIT)
    return parse_jsonl(checkpoints), metric_rows(parse_jsonl(metrics))


def metrics_rewound(args, task: str) -> bool:
    base = f"{args.loops_dir.rstrip('/')}/{task}"
    text = ssh_run(args.ctrl_ssh, ["sudo", "-n", "sh", "-c", f"ls {shlex.quote(base)} 2>/dev/null"])
    return any(name.startswith("metrics.jsonl.pre_resume_") for name in text.split())


def read_index(args, task: str) -> dict:
    out = ssh_run(args.ctrl_ssh, ["sudo", "-n", "docker", "exec", args.index_container,
                                  "python", "-c", INDEX_SCRIPT, task])
    return json.loads(out.strip().splitlines()[-1])


def read_gateway(args, pod_ssh: str, checkpoint_path: str) -> dict:
    text = ssh_run(pod_ssh, ["grep", "-aE", "restored tinker://|load_state tinker://", args.gateway_log])
    return gateway_lines(text, checkpoint_path)


def poll(what: str, check, timeout: float, every: float):
    """``check()`` until it returns a value (not None) or ``timeout`` seconds pass."""
    end = time.time() + timeout
    while True:
        value = check()
        if value is not None:
            return value
        if time.time() >= end:
            raise Fail(f"timed out after {timeout:.0f} s waiting for {what}")
        time.sleep(every)


# -- subcommands ---------------------------------------------------------------------------------------------------

def cmd_place(args) -> None:
    platform, _ = clients(args)
    if args.offer_id:
        offers = [args.offer_id]
    else:
        page = http_json("GET", f"{args.api_url.rstrip('/')}/api/v1/compute/offers?gpu={GPU_FAMILY}&provider=lium"
                                "&limit=100")[1]
        offers = offer_candidates(page)
        if not offers:
            raise Fail(f"no non-spot Lium {GPU_FAMILY} offer listed; pass --offer-id lium:<node>:1")
    quote = None
    for offer in offers[:args.max_offers]:
        training = {"groups_per_batch": args.groups_per_batch, "max_completion_tokens": args.max_completion_tokens}
        body = {"mode": "lora", "model": MODEL, "offer_id": offer, "deadline_hours": args.deadline_hours,
                "max_tokens": args.max_tokens, "environments": ENVIRONMENTS, "training": training}
        status, answer = platform.post("/api/v1/rl-orders/quotes", body, ok=(201, 409, 422))
        if status == 201:
            quote = answer
            break
        code = (answer.get("error") or {}).get("code") if isinstance(answer, dict) else None
        if code not in ("offer_unavailable", "offer_too_small"):
            raise Fail(f"quote refused ({status}): {error_text(answer)}")
        log(f"offer {offer}: {code}; trying the next one")
    if quote is None:
        raise Fail("no listed offer could be quoted")
    log(f"quote {quote['id']}: ${quote.get('price_usd')} on {quote.get('offer_id')}, queue {quote.get('queue')}")
    _, order = platform.post("/api/v1/rl-orders", {"quote_id": quote["id"]},
                             headers={"Idempotency-Key": f"e2e-pod-loss-{uuid.uuid4().hex}"}, ok=(200, 201))
    state = {"order_id": order["id"], "quote_id": quote["id"], "offer_id": quote.get("offer_id"),
             "executor_id": offer_executor(str(quote.get("offer_id"))), "price_usd": quote.get("price_usd"),
             "placed_at": time.time(), "task_id": order.get("task_id"), "wait_step": WAIT_STEP}
    save_state(args, state)
    log(f"order {order['id']} ({order.get('status')}); state in {state_path(args, order['id'])}")


def cmd_wait_step(args) -> None:
    platform, _ = clients(args)
    state = load_state(args)
    state["wait_step"] = args.step

    def reached():
        order = platform.order(state["order_id"])
        if order.get("status") in TERMINAL_ORDER:
            raise Fail(f"the order ended {order['status']} ({order.get('status_reason')})")
        progress = order.get("progress") or {}
        log(f"status {order.get('status')}, progress {progress}")
        if int(progress.get("step") or 0) >= args.step:
            state["task_id"] = order.get("task_id")
            return progress
        return None

    progress = poll(f"progress.step >= {args.step}", reached, args.timeout, args.every)
    state["step_reached_at"] = time.time()
    save_state(args, state)
    log(f"step {progress.get('step')}, last checkpoint at {progress.get('last_checkpoint_at')}")


def cmd_kill_pod(args) -> None:
    platform, _ = clients(args)
    provider = lium(args)
    state = load_state(args)
    if state.get("t_kill"):
        raise Fail(f"the pod was already killed at {state['t_kill']} (state file)")
    task = task_of(platform, state)
    order = platform.order(state["order_id"])
    if order.get("status") != "running":
        raise Fail(f"the order is {order.get('status')}, not running")
    # Everything the checks need is read before the pod is destroyed: a broken ssh or index fails here.
    records, rows = loop_files(args, task)
    loop = loop_doc(args, task) or {}
    step = max(int(loop.get("step") or 0), int((order.get("progress") or {}).get("step") or 0))
    record = last_record_before(records, step)
    if record is None:
        raise Fail(f"no resumable checkpoint record at or before step {step}")
    entry = index_entry(read_index(args, task), record["state_path"])
    if entry is None:
        raise Fail(f"the private index has no entry for {record['state_path']}")
    if args.pod_id:
        pod = {"id": args.pod_id}
    else:
        found = trainer_pods(provider.pods(), executor_id=state.get("executor_id"))
        if len(found) != 1:
            raise Fail(f"{len(found)} live trainer pods on executor {state.get('executor_id')}: pass --pod-id "
                       "(see --help for the D1 query)")
        pod = found[0]
    log(f"destroying pod {pod['id']} ({pod.get('name')}) at step {step}; resume point {record['state_path']}")
    t_kill = time.time()
    provider.destroy(pod["id"])
    state.update(t_kill=t_kill, killed_pod=pod, step_at_kill=step, loop_at_kill=loop,
                 index_entry=entry, checkpoint_record=record)
    try:     # rows logged between the read above and the destroy belong before the kill
        records, rows = loop_files(args, task)
    except Fail as error:
        log(f"re-read after the kill failed ({error}); keeping the read from before it")
    state["metrics_rows_at_kill"] = len(rows)
    state["kl_before_kill"] = kl_values(rows[-KL_WINDOW:])
    state["checkpoint_record"] = last_record_before(records, step) or record
    save_state(args, state)
    log(f"t_kill {t_kill:.0f}; {len(rows)} metrics rows before the kill, last batch "
        f"{rows[-1][BATCH_KEY] if rows else None}")


def cmd_wait_resume(args) -> None:
    platform, _ = clients(args)
    state = load_state(args)
    if not state.get("t_kill"):
        raise Fail("run kill-pod first")
    task, threshold = task_of(platform, state), int(state.get("wait_step", WAIT_STEP))

    def resumed():
        loop = loop_doc(args, task) or {}
        order = platform.order(state["order_id"])
        if order.get("status") in TERMINAL_ORDER:
            raise Fail(f"the order ended {order['status']} ({order.get('status_reason')})")
        step = int((order.get("progress") or {}).get("step") or 0)
        restarted = any(float(t) >= state["t_kill"] for t in loop.get("restarts", []))
        log(f"loop {loop.get('state')} step {loop.get('step')} restarted {restarted}; order step {step}")
        if loop.get("state") == "gave_up":
            raise Fail(f"the loop gave up ({loop.get('reason')})")
        if restarted and loop.get("state") == "running" and step > threshold and int(loop.get("step", 0)) > threshold:
            return loop
        return None

    loop = poll(f"loop.state running and progress.step > {threshold}", resumed, args.timeout, args.every)
    state["resumed_at"], state["loop_at_resume"] = time.time(), loop
    try:
        candidates = trainer_pods(lium(args).pods(), exclude=[state["killed_pod"]["id"]])
    except (Fail, OSError) as error:
        candidates = []
        log(f"Lium listing failed: {error}")
    state["replacement_candidates"] = candidates
    for pod in candidates:
        log(f"candidate replacement pod {pod['id']} {pod['name']} on {pod['executor_id']}: {pod['ssh']}")
    pod_ssh = args.pod_ssh or (candidates[0]["ssh"] if len(candidates) == 1 else None)
    if pod_ssh:
        state["pod_ssh"] = pod_ssh
        try:
            state["gateway_lines"] = read_gateway(args, pod_ssh, state["checkpoint_record"]["state_path"])
            log(f"gateway lines: {state['gateway_lines']}")
        except Fail as error:
            log(f"gateway log not read now ({error}); verify retries it")
    else:
        log("replacement pod not identified: pass --pod-ssh to verify while the order runs")
    save_state(args, state)


def cmd_verify(args) -> None:
    platform, admin = clients(args)
    state = load_state(args)
    for key in ("t_kill", "checkpoint_record", "metrics_rows_at_kill", "index_entry"):
        if key not in state:
            raise Fail(f"state has no {key}: run kill-pod (and wait-resume) first")
    task, t_kill, record = task_of(platform, state), float(state["t_kill"]), state["checkpoint_record"]
    failures: list[str] = []

    def check(name: str, problem: str | None) -> None:
        log(f"{'ok  ' if problem is None else 'FAIL'} {name}{'' if problem is None else ': ' + problem}")
        if problem is not None:
            failures.append(f"{name}: {problem}")

    view = admin.get(f"/admin/v1/training/{task}")
    loop = view.get("loop") or {}
    log(f"observation: loop.restarts = {loop.get('restarts')} (expected 1)")
    check("failure count", None if loop.get("failures") == 0 else f"loop.failures = {loop.get('failures')}")

    _, rows = loop_files(args, task)
    batch = int(record["batch"])
    cut = rows_after_kill(rows, int(state["metrics_rows_at_kill"]), batch, metrics_rewound(args, task))
    check("step continuity", check_step_continuity(rows, cut, batch))

    pod_ssh = args.pod_ssh or state.get("pod_ssh")
    lines = state.get("gateway_lines") or {}
    if pod_ssh and not (lines.get("restored") and lines.get("load_state")):
        try:
            lines = read_gateway(args, pod_ssh, record["state_path"])
            state["gateway_lines"] = lines
        except Fail as error:
            log(f"gateway log unreadable ({error})")
    restored, loaded = lines.get("restored"), lines.get("load_state")
    if restored is None:
        check("adapter continuity", f"no 'restored {record['state_path']} ...' line in the replacement's log")
    else:
        check("adapter continuity", check_hashes(restored["sha256"], index_hashes(state["index_entry"])))
    check("optimizer continuity (load_state)",
          None if loaded and loaded["load_optimizer"] else
          f"no 'load_state {record['state_path']} load_optimizer=True' line")
    after = rows[cut:]
    first_kl = None if not after or after[0].get(KL_KEY) is None else float(after[0][KL_KEY])
    check("optimizer continuity (kl)", check_kl(first_kl, state.get("kl_before_kill") or []))

    spend = admin.get(f"/admin/v1/training/{task}/spend")
    span = dead_span_near(spend.get("dead") or [], t_kill)
    check("billing (dead span)", None if span else f"no dead span starting within {DEAD_SPAN_WINDOW_S:.0f} s of "
                                                   f"t_kill {t_kill:.0f}: {spend.get('dead')}")
    check("billing (unbilled tokens)", None if int(spend.get("unbilled_tokens") or 0) > 0 else
          f"unbilled_tokens = {spend.get('unbilled_tokens')}")
    state["verify_spend"] = {"dead": spend.get("dead"), "unbilled_tokens": spend.get("unbilled_tokens")}
    save_state(args, state)

    def ended():
        order = platform.order(state["order_id"])
        checkpoint = order.get("checkpoint")
        log(f"status {order.get('status')} ({order.get('status_reason')}), progress {order.get('progress')}, "
            f"delivery latest {None if not checkpoint else (checkpoint.get('kind'), checkpoint.get('name'))}")
        if order.get("status") in TERMINAL_ORDER and (checkpoint or order.get("status") != "completed"):
            return order
        return None

    try:
        order = poll("the order's end and delivery", ended, args.timeout if args.wait_end else 0, args.every)
        latest = order.get("checkpoint") or {}
        check("end state", None if order.get("status") == "completed"
              and (latest.get("kind"), latest.get("name")) == ("weights", "final") else
              f"status {order.get('status')} ({order.get('status_reason')}), latest "
              f"{latest.get('kind')}/{latest.get('name')}")
    except Fail as error:
        check("end state", str(error))
    state["verified_at"], state["verify_failures"] = time.time(), failures
    save_state(args, state)
    if failures:
        raise Fail("; ".join(failures))


# -- CLI -----------------------------------------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--order", help="order id (default: the single e2e-*.json in --state-dir)")
    common.add_argument("--state-dir", default=".", help="where e2e-<order>.json is kept (default: .)")
    common.add_argument("--api-url", default="https://app.reliqua.ai")
    common.add_argument("--api-key-file", default="~/.config/reliquary/platform-api.key",
                        help="platform API key (rlq_..., scope orders:write)")
    common.add_argument("--lium-url", default="https://lium.io/api")
    common.add_argument("--lium-key-file", default="~/.config/reliquary/lium.key",
                        help="the Lium account that rents the platform's pods (header X-API-KEY)")
    common.add_argument("--admin-url", default="http://127.0.0.1:8790",
                        help="subnet admin (on ctrl-01; tunnel it from elsewhere); secret: $RELIQUARY_ADMIN_SECRET")
    common.add_argument("--r2-public-env", default="~/.config/reliquary/r2-public.env",
                        help="R2_PUBLIC_ENDPOINT, R2_PUBLIC_ACCESS_KEY_ID, R2_PUBLIC_SECRET_ACCESS_KEY[, R2_PUBLIC_BUCKET]")
    common.add_argument("--ctrl-ssh", default="ctrl-01", help="ssh target of ctrl-01 (loop state dir, index)")
    common.add_argument("--loops-dir", default="/var/lib/reliquary/lora-loops", help="lora-loops state dir on ctrl-01")
    common.add_argument("--index-container", default="lora-loops",
                        help="ctrl-01 container with the private bucket's R2_* variables and reliquary installed")
    common.add_argument("--pod-ssh", help="replacement pod's ssh target or Lium ssh_connect_cmd "
                                          "('ssh root@<ip> -p <port>')")
    common.add_argument("--gateway-log", default="/root/trainer/miles/gateway.log",
                        help="the gateway log on the pod ($RELIQUARY_MILES_OUTPUT_DIR/gateway.log)")
    common.add_argument("--every", type=float, default=30.0, help="poll interval, seconds")

    parser = argparse.ArgumentParser(
        prog="lora_rl_pod_loss_e2e.py", formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Manual end-to-end test of a managed LoRA RL order losing its pod mid-run (Task E1).",
        epilog=__doc__.split("\n\n", 1)[1])
    sub = parser.add_subparsers(dest="command", required=True, metavar="{place,wait-step,kill-pod,wait-resume,verify}")
    place = sub.add_parser("place", parents=[common], help=f"quote and place the order ({MODEL}, one Lium "
                                                            f"{GPU_FAMILY}, dapo_math, 3 h, 20M tokens)")
    place.add_argument("--offer-id", help="lium:<node id>:1 (default: the listed non-spot Lium H200 offers, in order)")
    place.add_argument("--deadline-hours", type=float, default=DEADLINE_HOURS)
    place.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    place.add_argument("--groups-per-batch", type=int, default=TRAINING["groups_per_batch"])
    place.add_argument("--max-completion-tokens", type=int, default=TRAINING["max_completion_tokens"])
    place.add_argument("--max-offers", type=int, default=5, help="listed offers tried before giving up")
    place.set_defaults(func=cmd_place)
    wait = sub.add_parser("wait-step", parents=[common], help="wait until progress.step >= N")
    wait.add_argument("step", type=int, nargs="?", default=WAIT_STEP, help=f"default {WAIT_STEP}")
    wait.add_argument("--timeout", type=float, default=7200.0)
    wait.set_defaults(func=cmd_wait_step)
    kill = sub.add_parser("kill-pod", parents=[common], help="snapshot the resume point, destroy the order's pod "
                                                             "(Lium), record t_kill")
    kill.add_argument("--pod-id", help="the Lium pod id (rl_trainer_pods.provider_pod_id); default: found in the "
                                       "Lium listing on the order's executor")
    kill.set_defaults(func=cmd_kill_pod)
    resume = sub.add_parser("wait-resume", parents=[common], help="wait until loop.state is running and "
                                                                  "progress.step > N again")
    resume.add_argument("--timeout", type=float, default=5400.0)
    resume.set_defaults(func=cmd_wait_resume)
    verify = sub.add_parser("verify", parents=[common], help="check continuity, billing and the end state")
    verify.add_argument("--timeout", type=float, default=6 * 3600.0, help="wait for the order's end and delivery")
    verify.add_argument("--no-wait-end", dest="wait_end", action="store_false",
                        help="check the end state once instead of waiting for it")
    verify.set_defaults(func=cmd_verify)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
    except Fail as error:
        print(f"FAIL {error}", flush=True)
        return 1
    except Exception as error:  # noqa: BLE001 - one verdict line whatever broke
        print(f"FAIL {type(error).__name__}: {error}", flush=True)
        return 1
    print("PASS", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
