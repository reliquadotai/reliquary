#!/usr/bin/env python3
"""Measure a checkpoint's token weight (docs/design/2026-11-29-base-task-design.md section 8).

vLLM, one saturating batch of synthetic 512-token prompts, each forced to 2,048 output tokens. Prints the
H100-seconds per output token and, against a reference run of Qwen3.8-27B FP8, the weight rounded to 0.05.

    # the reference, once
    python scripts/token_weight_bench.py Qwen/Qwen3.8-27B-FP8@SHA --reference --output ref.json
    # any other checkpoint
    python scripts/token_weight_bench.py ORG/MODEL@SHA --reference-result ref.json --output model.json [--publish]

``--dry-run`` prints the plan and loads nothing. ``--publish`` writes the weight to the registry's table.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from reliquary.shared.token_weights import round_weight, split_checkpoint  # noqa: E402

PROMPT_TOKENS = 512
OUTPUT_TOKENS = 2048
# Pin the scheduler limit so hybrid checkpoints fit the H100's state cache.
MAX_NUM_SEQS = 256
NUM_PROMPTS = 1024
SEED = 0


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", help="repo@<40-hex commit sha>")
    ref = p.add_mutually_exclusive_group(required=True)
    ref.add_argument("--reference", action="store_true", help="this run is the reference (weight 1.0)")
    ref.add_argument("--reference-result", type=Path, help="the reference run's --output JSON")
    p.add_argument("--tensor-parallel-size", type=int, default=1, help="GPUs; H100-seconds = wall time x GPUs")
    p.add_argument("--num-prompts", type=int, default=NUM_PROMPTS)
    p.add_argument("--max-model-len", type=int, default=PROMPT_TOKENS + OUTPUT_TOKENS)
    p.add_argument("--any-gpu", action="store_true", help="run on a card that is not an H100 (not publishable)")
    p.add_argument("--output", type=Path, help="write the result JSON here")
    p.add_argument("--publish", action="store_true", help="write the weight to the registry's token_weights")
    p.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    args = p.parse_args(argv)
    try:
        split_checkpoint(args.checkpoint)
    except ValueError as exc:
        p.error(str(exc))
    if args.publish and args.any_gpu:
        p.error("--publish needs an H100 run")
    if args.num_prompts < 1 or args.tensor_parallel_size < 1:
        p.error("--num-prompts and --tensor-parallel-size must be positive")
    return args


def build_plan(args: argparse.Namespace) -> dict:
    repo, revision = split_checkpoint(args.checkpoint)
    return {
        "checkpoint": args.checkpoint, "repo": repo, "revision": revision,
        "engine": "vllm", "tensor_parallel_size": args.tensor_parallel_size,
        "num_prompts": args.num_prompts, "prompt_tokens": PROMPT_TOKENS, "output_tokens": OUTPUT_TOKENS,
        "max_model_len": args.max_model_len, "max_num_seqs": MAX_NUM_SEQS, "seed": SEED,
        "sampling": {"temperature": 0.6, "top_p": 0.95, "min_tokens": OUTPUT_TOKENS, "max_tokens": OUTPUT_TOKENS,
                     "ignore_eos": True},
        "reference": True if args.reference else str(args.reference_result),
        "output": None if args.output is None else str(args.output),
        "publish": args.publish, "any_gpu": args.any_gpu,
    }


def reference_seconds_per_token(path: Path, *, publish: bool) -> tuple[str, float]:
    result = json.loads(path.read_text(encoding="utf-8"))
    if not result.get("reference"):
        raise SystemExit(f"{path} is not a reference run")
    if publish and "H100" not in str(result.get("device", "")):
        raise SystemExit(f"{path} was measured on {result.get('device')!r}, not an H100: it cannot be published against")
    return result["checkpoint"], float(result["h100_seconds_per_output_token"])


def check_device(device: str, *, any_gpu: bool) -> None:
    if "H100" not in device and not any_gpu:
        raise SystemExit(f"this card is {device}, not an H100: rerun on an H100 or pass --any-gpu")


def weight_against(seconds_per_token: float, reference_seconds: float) -> float:
    return round_weight(seconds_per_token / reference_seconds)


def run_bench(plan: dict) -> dict:
    import random

    import torch
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    device = torch.cuda.get_device_name(0)
    check_device(device, any_gpu=plan["any_gpu"])  # before loading any weights
    llm = LLM(model=plan["repo"], revision=plan["revision"], tensor_parallel_size=plan["tensor_parallel_size"],
              max_model_len=plan["max_model_len"], max_num_seqs=plan["max_num_seqs"], seed=plan["seed"])
    vocab = llm.get_tokenizer().vocab_size
    rng = random.Random(plan["seed"])
    prompts = [TokensPrompt(prompt_token_ids=[rng.randrange(vocab) for _ in range(plan["prompt_tokens"])])
               for _ in range(plan["num_prompts"])]
    params = SamplingParams(**plan["sampling"], seed=plan["seed"])
    llm.generate(prompts[:8], SamplingParams(max_tokens=16), use_tqdm=False)  # warm up kernels and graphs
    started = time.perf_counter()
    outputs = llm.generate(prompts, params, use_tqdm=False)
    wall = time.perf_counter() - started
    generated = sum(len(o.outputs[0].token_ids) for o in outputs)
    return {"device": device, "wall_seconds": wall, "output_tokens": generated,
            "h100_seconds_per_output_token": wall * plan["tensor_parallel_size"] / generated}


def main(argv=None) -> int:
    args = parse_args(argv)
    plan = build_plan(args)
    if args.dry_run:
        print(json.dumps({"plan": plan}, indent=2))
        return 0
    reference = None if args.reference else reference_seconds_per_token(args.reference_result, publish=args.publish)
    measured = run_bench(plan)
    spt = measured["h100_seconds_per_output_token"]
    weight = 1.0 if args.reference else weight_against(spt, reference[1])
    result = {**plan, **measured, "reference": bool(args.reference),
              "reference_checkpoint": args.checkpoint if args.reference else reference[0], "weight": weight}
    print(f"{args.checkpoint}: {spt:.6e} H100-seconds per output token, weight {weight:.2f}")
    if args.output is not None:
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.publish:
        import asyncio

        from reliquary.infrastructure.task_registry_store import read_token_weights, set_token_weight

        published_reference = asyncio.run(read_token_weights()).reference
        if not args.reference and published_reference != reference[0]:
            raise SystemExit(f"measured against {reference[0]}, but the table's reference is {published_reference}")
        asyncio.run(set_token_weight(args.checkpoint, weight, reference=args.reference))
        print("published to the registry's token_weights")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
