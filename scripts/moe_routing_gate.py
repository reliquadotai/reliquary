"""GPU gate of the routing rule on a replayed MoE base (Qwen4): miner, market, reveals, HF replay and windows in
one process.

1. An in-process market (``JobBoard`` with its store, ``RevealBook``, the market routes) takes ``--prompts`` jobs
   of ``--rollouts`` sequences for the base and for each adapter (``--adapters``), half ``"upload"``, half
   ``"commit"``; the prompts share a system prefix.
2. A ``TinkerMiner`` on ``VLLMRolloutGenerator(routing=True)`` serves them; the gateway side asks a reveal of every
   delivered sequence and reads it back.
3. The vLLM engine is shut down; the HF model (``load_text_only_model``, fp32 head) replays each revealed routing
   with ``RouterReplay`` (adapters through ``attach_lora``), recomputes the forced draw at every completion position
   and posts the routing statistic to the market.
4. Per label (base, each adapter): token-weighted match, share of sequences under ``--seq-floor``, the worst
   sequence, and the largest ratio of the ``group_size``-sequence windows against ``group_threshold``.

    python scripts/moe_routing_gate.py MODEL --adapters A1 A2 ... --prompts 32 --rollouts 2 [--kv-cache-bytes 4e9]

Prints ``ROUTING_GATE_PASS`` and exits 0 when every check holds, else each failure and exits 1.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Callable

MEAN_FLOOR = 0.98
GATEWAY_TOKEN = "gate"
MINER_HOTKEY = "5GateMiner"
VALIDATOR_HOTKEY = "5GateValidator"
SYSTEM = ("You are a careful assistant. Answer in full sentences, explain each step of your reasoning, and end with "
          "a short summary of the main points.")
TOPICS = (
    "how a heat pump moves heat from a cold place to a warm one",
    "the trade-offs between hash tables and balanced search trees, with code",
    "how a city water network is designed, from reservoir to tap",
    "a week of meals for a family of four on a tight budget",
    "how vaccines are tested, from the lab to approval",
    "the causes and consequences of the 1929 stock market crash",
    "three different proofs that there are infinitely many primes",
    "how to plan the logistics of a small music festival",
    "the life cycle of a star, from nebula to remnant",
    "how a compiler turns a for loop into machine code",
)


# ---- pure helpers (unit-tested) ------------------------------------------------------------------------------

def window_ratios(stats: list[tuple[int, int]], size: int) -> list[float]:
    """``sum(cells_over) / sum(cells)`` of every run of ``size`` consecutive sequences."""
    out = []
    for start in range(len(stats) - size + 1):
        over = sum(o for o, _ in stats[start:start + size])
        cells = sum(c for _, c in stats[start:start + size])
        out.append(over / cells if cells else 0.0)
    return out


def summarise(records: list[dict], *, seq_floor: float, group_size: int) -> dict:
    """One label's sequences (``match``, ``tokens``, ``cells_over``, ``cells``, ``job_id``, ``index``, in audit
    order) -> its numbers."""
    tokens = sum(r["tokens"] for r in records)
    worst = min(records, key=lambda r: r["match"]) if records else None
    ratios = window_ratios([(r["cells_over"], r["cells"]) for r in records], group_size)
    return {
        "sequences": len(records),
        "tokens": tokens,
        "match": sum(r["match"] * r["tokens"] for r in records) / tokens if tokens else 0.0,
        "under_floor": sum(r["match"] < seq_floor for r in records) / len(records) if records else 0.0,
        "worst": None if worst is None else {"job_id": worst["job_id"], "index": worst["index"],
                                             "match": worst["match"]},
        "windows": len(ratios),
        "max_window_ratio": max(ratios) if ratios else None,
        "cells_over": sum(r["cells_over"] for r in records),
        "cells": sum(r["cells"] for r in records),
    }


def gate_failures(summaries: dict[str, dict], faults: list[str], *, mean_floor: float, seq_floor: float,
                  group_threshold: float) -> list[str]:
    """Every reason the gate fails; empty when it passes."""
    out = list(faults)
    tokens = sum(s["tokens"] for s in summaries.values())
    mean = sum(s["match"] * s["tokens"] for s in summaries.values()) / tokens if tokens else 0.0
    if not summaries or tokens == 0:
        out.append("no sequence scored")
    elif mean < mean_floor:
        out.append(f"mean match {mean:.4f} < {mean_floor}")
    for label, s in summaries.items():
        if s["under_floor"] > 0:
            out.append(f"{label}: {s['under_floor']:.2%} of sequences under {seq_floor} "
                       f"(worst {s['worst']['match']:.4f} at {s['worst']['job_id']}/{s['worst']['index']})")
        if s["windows"] == 0:
            out.append(f"{label}: no full window ({s['sequences']} sequences)")
        elif s["max_window_ratio"] > group_threshold:
            out.append(f"{label}: window ratio {s['max_window_ratio']:.5f} > {group_threshold}")
    return out


def load_attach_lora(path: str | None) -> Callable | None:
    """``reliquary.lora.apply.attach_lora`` when importable, else the one in the file at ``path``, else None."""
    try:
        from reliquary.lora.apply import attach_lora
        return attach_lora
    except ImportError:
        pass
    if path is None:
        return None
    spec = importlib.util.spec_from_file_location("gate_lora_apply", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.attach_lora


def fresh_work_dir(path: str | Path) -> Path:
    """``path``, created when missing; ValueError when it already holds files (another run's market stores)."""
    work = Path(path)
    if work.exists() and (not work.is_dir() or any(work.iterdir())):
        raise ValueError(f"work directory {work} is not empty: pass a new --work for each run")
    work.mkdir(parents=True, exist_ok=True)
    return work


def adapter_labels(dirs: list[str]) -> list[str]:
    """A unique label per adapter dir (its name, suffixed when two share it)."""
    labels: list[str] = []
    for d in dirs:
        name = Path(d).name or "adapter"
        label, n = name, 2
        while label in labels or label == "base":
            label, n = f"{name}-{n}", n + 1
        labels.append(label)
    return labels


# ---- GPU phases ----------------------------------------------------------------------------------------------

def _adapter_tar(adapter_dir: Path) -> bytes:
    import io
    import tarfile

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            tar.add(str(adapter_dir / name), arcname=name)
    return buf.getvalue()


def _prompts(tokenizer, n: int) -> list[list[int]]:
    out = []
    for i in range(n):
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": f"Explain {TOPICS[i % len(TOPICS)]}. (Request {i}.)"}]
        ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                            return_dict=True)["input_ids"]
        out.append(list(ids[0] if ids and isinstance(ids[0], list) else ids))
    return out


def _preemptions(llm: Any) -> int | None:
    try:
        return int(sum(getattr(m, "value", 0) for m in llm.get_metrics() if "preempt" in m.name))
    except Exception:  # noqa: BLE001 - metrics are informative only
        return None


def _close_engine(generator, before: set[int]) -> None:
    """Free the GPU for the HF auditor: shut the engine core and kill the processes it spawned."""
    import contextlib
    import gc
    import os
    import signal
    import time

    import torch

    from reliquary.miner.engine_reaper import child_pids

    with contextlib.suppress(Exception):
        generator._llm.llm_engine.engine_core.shutdown()
    generator._llm = None
    gc.collect()
    for pid in set(child_pids()) - before:
        with contextlib.suppress(OSError):
            os.kill(pid, signal.SIGKILL)
    end = time.monotonic() + 180
    while time.monotonic() < end:
        free, total = torch.cuda.mem_get_info()
        if free > 0.8 * total:
            return
        time.sleep(2)
    print("warning: the GPU is still not free after the engine shut down", flush=True)


def _market(args, family, shape, work: Path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from reliquary.moe.reveals import RevealBook
    from reliquary.moe.windows import GroupWindows
    from reliquary.tinker_market.jobs import JobBoard
    from reliquary.tinker_market.routes import build_router
    from reliquary.tinker_market.store import JobStore

    audit = family.moe_audit
    board = JobBoard(vocab_size=args.vocab_size, lease_s=3600.0, result_ttl_s=7200.0, routing_shape=shape,
                     store=JobStore(work / "jobs.db"), commitment_ttl_s=audit.commitment_ttl_s)
    outcomes: list[tuple[str, str, str]] = []
    book = RevealBook(work / "reveals.db", base=family.id, shape=shape, deadline_s=audit.reveal_deadline_s,
                      on_outcome=lambda hotkey, outcome, key: outcomes.append((hotkey, outcome, key)))
    windows = GroupWindows(work / "windows.db", size=audit.group_size, threshold=audit.group_threshold)
    window_failures: list[str] = []

    def routing_stats(miner, job_id, index, over, cells, first_row=None):
        layers = family.shape.num_layers
        allowance = (audit.group_allowance(first_row=first_row, rows=cells // layers, layers=layers)
                     if audit.group_bands and first_row is not None and cells % layers == 0 else None)
        if windows.add(miner, family.id, over, cells, f"{job_id}/{index}", allowance=allowance):
            window_failures.append(f"{job_id}/{index}")

    async def gateway_auth(token: str) -> bool:
        return token == GATEWAY_TOKEN

    app = FastAPI()
    app.include_router(build_router(board, gateway_auth=gateway_auth, validator_hotkey=VALIDATOR_HOTKEY,
                                    verify=False, reveals=book, routing_stats=routing_stats))
    return app, TestClient(app), TestClient(app), outcomes, window_failures


def _serve(args, family, shape, work: Path, labels: list[str], adapters: list[Path]):
    """Phases 1-2: the jobs served and every sequence revealed. Returns (jobs, results, reveals, faults, gateway
    client, preemptions, market window failures)."""
    import hashlib
    import secrets
    import threading
    import time

    from transformers import AutoTokenizer

    from reliquary.miner.engine_reaper import child_pids
    from reliquary.miner.vllm_generation import VLLMRolloutGenerator
    from reliquary.moe.routing import decode_routing, routing_rows, routing_sha256
    from reliquary.moe.spool import RoutingSpool
    from reliquary.tinker_market.miner import AdapterCache, TinkerMiner, vllm_max_lora_rank

    _, miner_client, gw, _, window_failures = _market(args, family, shape, work)
    auth = {"Authorization": f"Bearer {GATEWAY_TOKEN}"}
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    prompts = _prompts(tokenizer, args.prompts)

    blobs: dict[str, bytes] = {}
    adapter_of: dict[str, dict | None] = {"base": None}
    ranks = [1]
    for label, path in zip(labels[1:], adapters):
        blob = _adapter_tar(path)
        sha = hashlib.sha256(blob).hexdigest()
        rank = int(json.loads((path / "adapter_config.json").read_text())["r"])
        ranks.append(rank)
        blobs[f"local://{label}"] = blob
        adapter_of[label] = {"sha256": sha, "url": f"local://{label}", "rank": rank}

    jobs: dict[str, dict] = {}
    for label in labels:
        for i, prompt in enumerate(prompts):
            job = {"job_id": f"{label}-{i}", "prompt_tokens": prompt, "num_samples": args.rollouts,
                   "max_tokens": args.max_tokens, "temperature": args.temperature,
                   "adapter": adapter_of[label], "nonce": secrets.token_hex(16),
                   "routing": "upload" if i % 2 == 0 else "commit"}
            reply = gw.post("/rl/trainer/tinker/jobs", headers=auth, json=job).json()
            if not reply.get("ok"):
                raise SystemExit(f"job {job['job_id']} refused by the market: {reply}")
            jobs[job["job_id"]] = dict(job, label=label)

    engine_rows: dict[tuple[str, int], int | None] = {}

    class _Generator(VLLMRolloutGenerator):
        def _build(self, model_path, revision):
            self._settings.update(limit_mm_per_prompt={"image": 0, "video": 0}, disable_log_stats=False)
            if args.kv_cache_bytes:
                self._settings["kv_cache_memory_bytes"] = int(args.kv_cache_bytes)
            return super()._build(model_path, revision)

        def take_routing(self, key):
            routed = super().take_routing(key)
            for i, r in enumerate(routed):
                engine_rows[(key, i)] = None if r is None else len(r)
            return routed

    before = set(child_pids())
    prompt_max = max(len(p) for p in prompts)
    generator = _Generator(args.model, max_model_len=prompt_max + args.max_tokens + 16,
                           gpu_memory_utilization=args.gpu_memory_utilization, max_num_seqs=args.max_num_seqs,
                           max_loras=max(1, len(adapters)),
                           max_lora_rank=args.max_lora_rank or vllm_max_lora_rank(args.model, max(ranks)),
                           routing=True)
    from reliquary.cli.main import _model_eos_ids

    miner = TinkerMiner(
        market_url="http://gate/rl", hotkey=MINER_HOTKEY, sign=lambda b: "00", validator_hotkey=VALIDATOR_HOTKEY,
        generator=generator, cache=AdapterCache(work / "adapters", max_adapters=max(64, len(labels) + 33),
                                                fetch=blobs.__getitem__),
        eos_ids=_model_eos_ids(args.model), max_jobs=32, wait_s=0.0,
        post=lambda url, body: miner_client.post(url.removeprefix("http://gate"), json=body).json(),
        routing_shape=shape, spool=RoutingSpool(work / "spool", max_bytes=8 << 30))

    results: dict[str, list[dict]] = {}
    reveals: dict[tuple[str, int], bytes] = {}
    faults: list[str] = []
    stop = threading.Event()

    def gateway() -> None:
        try:
            end = time.monotonic() + args.timeout_s
            pending = set(jobs)
            while pending and time.monotonic() < end:
                for job_id in sorted(pending):
                    reply = gw.get(f"/rl/trainer/tinker/jobs/{job_id}/result", headers=auth).json()
                    if reply.get("state") == "done":
                        results[job_id] = reply["sequences"]
                        pending.discard(job_id)
                    elif reply.get("state") == "failed":
                        faults.append(f"job {job_id} failed: {reply.get('error')}")
                        pending.discard(job_id)
                time.sleep(2.0)
            faults.extend(f"job {job_id} not delivered within {args.timeout_s} s" for job_id in sorted(pending))
            asked = []
            for job_id, seqs in sorted(results.items()):
                for idx in range(len(seqs)):
                    reply = gw.post("/rl/trainer/tinker/routing-requests", headers=auth,
                                    json={"job_id": job_id, "index": idx}).json()
                    if reply.get("ok"):
                        asked.append((job_id, idx))
                    else:
                        faults.append(f"reveal request {job_id}/{idx} refused: {reply}")
            end = time.monotonic() + family.moe_audit.reveal_deadline_s + 30
            waiting = set(asked)
            while waiting and time.monotonic() < end:
                for job_id, idx in sorted(waiting):
                    reply = gw.get(f"/rl/trainer/tinker/routing/{job_id}/{idx}", headers=auth).json()
                    if reply.get("state") == "pending":
                        continue
                    waiting.discard((job_id, idx))
                    if reply.get("state") != "revealed":
                        faults.append(f"reveal {job_id}/{idx}: {reply.get('state')}")
                        continue
                    prompt_len = len(jobs[job_id]["prompt_tokens"])
                    seq = results[job_id][idx]
                    rows = routing_rows(prompt_len, len(seq["tokens"]))
                    canonical = decode_routing(reply["routing"], shape, rows,
                                               max_bytes=rows * shape.layers * shape.top_k)
                    if routing_sha256(canonical) != seq.get("routing_sha256"):
                        faults.append(f"reveal {job_id}/{idx}: does not match the delivered commitment")
                    if "routing" in seq and decode_routing(seq["routing"], shape, rows,
                                                           max_bytes=len(canonical)) != canonical:
                        faults.append(f"upload {job_id}/{idx}: differs from the reveal")
                    reveals[(job_id, idx)] = canonical
                time.sleep(2.0)
            faults.extend(f"reveal {j}/{i} still pending" for j, i in sorted(waiting))
        except Exception as error:  # noqa: BLE001 - reported as a gate failure
            faults.append(f"gateway thread: {error!r}")
        finally:
            stop.set()

    thread = threading.Thread(target=gateway, name="gate-gateway", daemon=True)
    thread.start()
    miner.run(stop)
    thread.join()
    for job_id, seqs in results.items():
        prompt_len = len(jobs[job_id]["prompt_tokens"])
        for idx, seq in enumerate(seqs):
            want = routing_rows(prompt_len, len(seq["tokens"]))
            got = engine_rows.get((job_id, idx))
            if got != want:
                faults.append(f"engine rows {job_id}/{idx}: {got} != prompt + completion - 1 = {want}")
    preemptions = _preemptions(generator._llm)
    _close_engine(generator, before)
    return jobs, results, reveals, faults, gw, preemptions, window_failures


def _score(args, family, jobs, results, reveals, labels, adapters, attach_lora, gw) -> dict[str, list[dict]]:
    """Phase 3: each revealed sequence replayed and its forced draw recomputed; the statistic posted."""
    import torch

    from reliquary.environment.forced_sampling import pick_rows
    from reliquary.moe.replay import RouterReplay
    from reliquary.moe.routing import routing_rows
    from reliquary.protocol.rl_draw import lease_uniforms
    from reliquary.shared.modeling import load_text_only_model
    from reliquary.tinker_market.miner import DRAW

    torch.backends.cuda.matmul.allow_tf32 = False
    placed = {} if args.device == "cpu" else {"device_map": args.device}
    model = load_text_only_model(args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa", **placed).eval()
    head = model.lm_head.weight.detach().float()
    model.lm_head = torch.nn.Identity()
    auth = {"Authorization": f"Bearer {GATEWAY_TOKEN}"}
    records: dict[str, list[dict]] = {label: [] for label in labels}
    adapter_dir = dict(zip(labels[1:], adapters))
    with RouterReplay(model, inv_epsilon=family.moe_audit.inv_epsilon) as replay:
        for label in labels:
            detach = attach_lora(model, adapter_dir[label]) if label in adapter_dir else (lambda: None)
            try:
                for job_id in sorted((j for j in results if jobs[j]["label"] == label),
                                     key=lambda j: int(j.rsplit("-", 1)[1])):
                    job = jobs[job_id]
                    prompt = job["prompt_tokens"]
                    for idx, seq in enumerate(results[job_id]):
                        canonical = reveals.get((job_id, idx))
                        if canonical is None:
                            continue
                        tokens = seq["tokens"]
                        replay.set(canonical, routing_rows(len(prompt), len(tokens)), len(prompt))
                        ids = torch.tensor([list(prompt) + list(tokens)], device=args.device)
                        with torch.no_grad():
                            hidden = model(input_ids=ids, use_cache=False).logits[0]
                        over, cells = replay.stats()
                        hidden = hidden[len(prompt) - 1:len(prompt) - 1 + len(tokens)]
                        uniforms = lease_uniforms(job["nonce"], 0, 0, idx, len(tokens))
                        hits = 0
                        for a in range(0, len(tokens), 512):
                            logits = hidden[a:a + 512].float() @ head.T
                            picks = pick_rows(logits, uniforms[a:a + 512], draw=DRAW, t=job["temperature"])
                            hits += int((picks.cpu() == torch.tensor(tokens[a:a + 512])).sum())
                        reply = gw.post("/rl/trainer/tinker/routing-stats", headers=auth, json={
                            "job_id": job_id, "index": idx, "cells_over": over, "cells": cells}).json()
                        if not reply.get("ok"):
                            print(f"warning: routing-stats {job_id}/{idx} refused: {reply}", flush=True)
                        records[label].append({"job_id": job_id, "index": idx, "tokens": len(tokens),
                                               "match": hits / len(tokens), "cells_over": over, "cells": cells})
            finally:
                detach()
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model", help="local model dir (the qwen4 base)")
    parser.add_argument("--adapters", nargs="*", default=[], help="PEFT adapter dirs")
    parser.add_argument("--prompts", type=int, default=32)
    parser.add_argument("--rollouts", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--family", default="qwen4-35b-a3b")
    parser.add_argument("--seq-floor", type=float, default=None, help="default: the family's moe_audit.draw_floor")
    parser.add_argument("--mean-floor", type=float, default=MEAN_FLOOR)
    parser.add_argument("--lora-apply", default=None,
                        help="a file defining attach_lora, when reliquary.lora.apply is not importable")
    parser.add_argument("--kv-cache-bytes", type=float, default=None, help="small: forces preemption")
    parser.add_argument("--max-num-seqs", type=int, default=64)
    parser.add_argument("--max-lora-rank", type=int, default=0,
                        help="the engine's max_lora_rank (default: the market miner's rule for this base)")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--vocab-size", type=int, default=None, help="default: the model config's")
    parser.add_argument("--timeout-s", type=float, default=3600.0, help="for every job to be delivered")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--work", default="q4gate-work", help="an empty or new directory, one per run")
    parser.add_argument("--out", default=None, help="write the numbers as JSON here")
    args = parser.parse_args(argv)

    from reliquary.models.registry import family_by_id
    from reliquary.moe.routing import routing_shape

    family = family_by_id(args.family)
    shape = None if family is None else routing_shape(family)
    if shape is None:
        parser.error(f"{args.family} is not a replay base")
    audit = family.moe_audit
    seq_floor = audit.draw_floor if args.seq_floor is None else args.seq_floor
    adapters = [Path(d) for d in args.adapters]
    attach_lora = load_attach_lora(args.lora_apply)
    if adapters and attach_lora is None:
        parser.error("adapters need attach_lora: reliquary.lora.apply is not importable; pass --lora-apply PATH")
    if args.vocab_size is None:
        config = json.loads((Path(args.model) / "config.json").read_text())
        args.vocab_size = int((config.get("text_config") or config)["vocab_size"])
    labels = ["base"] + adapter_labels(args.adapters)
    try:
        work = fresh_work_dir(args.work)
    except ValueError as error:
        parser.error(str(error))

    jobs, results, reveals, faults, gw, preemptions, window_failures = _serve(
        args, family, shape, work, labels, adapters)
    print(f"served: {len(results)}/{len(jobs)} jobs, {len(reveals)} reveals, preemptions={preemptions}", flush=True)
    records = _score(args, family, jobs, results, reveals, labels, adapters, attach_lora, gw)
    summaries = {label: summarise(rs, seq_floor=seq_floor, group_size=audit.group_size)
                 for label, rs in records.items()}
    faults = faults + [f"market group window failed at {ref}" for ref in window_failures]
    failures = gate_failures(summaries, faults, mean_floor=args.mean_floor, seq_floor=seq_floor,
                             group_threshold=audit.group_threshold)
    for label, s in summaries.items():
        worst = s["worst"] or {}
        print(f"{label}: seqs={s['sequences']} match={s['match']:.4f} under_floor={s['under_floor']:.2%} "
              f"worst={worst.get('match', float('nan')):.4f} windows={s['windows']} "
              f"max_window_ratio={s['max_window_ratio']} cells_over={s['cells_over']}/{s['cells']}", flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps({
            "settings": {"prompts": args.prompts, "rollouts": args.rollouts, "max_tokens": args.max_tokens,
                         "kv_cache_bytes": args.kv_cache_bytes, "preemptions": preemptions,
                         "seq_floor": seq_floor, "mean_floor": args.mean_floor,
                         "group_size": audit.group_size, "group_threshold": audit.group_threshold},
            "labels": summaries, "failures": failures}, indent=1))
    if failures:
        for failure in failures:
            print(f"FAIL {failure}")
        return 1
    print("ROUTING_GATE_PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
