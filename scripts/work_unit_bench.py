"""Work-unit bench (LoRA market phase 0): how much a token costs by context length, an input token against an
output token, and the cost of mixing adapters in a batch, on one GPU.

    python scripts/work_unit_bench.py MODEL OUT.json [--adapters DIR ...] [--max-model-len 131072]

Per context (1k, 8k, 32k, 64k, 128k) it runs a batch with ``max_tokens=1`` (prefill time) then 512 tokens (prefill
+ decode) on the same random prompts, prefix caching off: decode rate = generated tokens after the first / (second
time - first time). Each context gets more sequences than fit at once, so the engine runs full batches. LoRA
overhead is measured on the LoRA-enabled engine, against its own no-adapter rate. Then 1k context with 1, 8, 32 adapters mixed
through ``--max-loras`` GPU slots. Prints and writes the rows and their ``factors``.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time

EDGES = {"<=8k": 8192, "8k-32k": 32768, "32k-64k": 65536, ">64k": 131072}
REF = 8192                                     # the edge of the 1.0 bucket
SEQS = {1024: 512, 8192: 256, 32768: 96, 65536: 48, 131072: 24}   # past what fits at once: full batches
DECODE = 512


def _rate(rows: list[dict], kind: str, context: int, adapters: int = 0) -> float | None:
    for r in rows:
        if r["kind"] == kind and r["context"] == context and r["adapters"] == adapters:
            return float(r["tok_s"])
    return None


def factors(rows: list[dict]) -> dict:
    """f[bucket] = decode rate at 8k / decode rate at the bucket's edge (so <=8k is 1.0); g = decode rate at 8k /
    prefill rate at 8k; lora_overhead[n] = decode rate at 1k / the same with n adapters mixed. A bucket with no
    row is listed in ``skipped``, never set to 0."""
    ref = _rate(rows, "decode", REF)
    f, skipped = {}, []
    for bucket, edge in EDGES.items():
        r = _rate(rows, "decode", edge)
        if not ref or not r:
            skipped.append(bucket)
        else:
            f[bucket] = round(ref / r, 4)
    pre = _rate(rows, "prefill", REF)
    base_1k = _rate(rows, "decode", 1024)
    overhead = {str(r["adapters"]): base_1k / float(r["tok_s"])
                for r in rows if r["kind"] == "decode" and r["context"] == 1024 and r["adapters"] and base_1k
                and r["tok_s"]}
    return {"f": f, "g": (ref / pre) if ref and pre else None, "lora_overhead": overhead, "skipped": skipped}


def rates(n: int, context: int, t1: float, t2: float) -> tuple[float, float]:
    """(prefill tok/s, decode tok/s) from the max_tokens=1 time t1 and the full time t2."""
    if t2 <= t1:
        raise ValueError(f"decode time {t2:.3f}s not above prefill time {t1:.3f}s at {context}")
    return n * (context - DECODE) / t1, n * (DECODE - 1) / (t2 - t1)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--adapters", nargs="*", default=[])
    ap.add_argument("--max-model-len", type=int, default=131072)
    ap.add_argument("--gpu-util", type=float, default=0.9)
    ap.add_argument("--max-lora-rank", type=int, default=32)
    ap.add_argument("--max-num-seqs", type=int, default=256)  # one Mamba cache block per sequence
    ap.add_argument("--max-loras", type=int, default=8)     # GPU slots; MoE LoRA buffers grow with it
    a = ap.parse_args(argv)
    import os
    os.environ.setdefault("VLLM_USE_V2_MODEL_RUNNER", "1")
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    lora = ({"enable_lora": True, "max_loras": min(len(a.adapters), a.max_loras), "max_lora_rank": a.max_lora_rank}
            if a.adapters else {})
    llm = LLM(model=a.model, trust_remote_code=True, max_model_len=a.max_model_len,
              gpu_memory_utilization=a.gpu_util, enable_prefix_caching=False,
              max_num_seqs=a.max_num_seqs,
              limit_mm_per_prompt={"image": 0, "video": 0}, **lora)
    rng = random.Random(0)
    rows: list[dict] = []

    def timed(prompts, max_tokens, loras=None) -> float:
        sp = SamplingParams(temperature=1.0, max_tokens=max_tokens, ignore_eos=True)
        kw = {"lora_request": loras} if loras is not None else {}
        t0 = time.time()
        llm.generate([{"prompt_token_ids": p} for p in prompts], sp, use_tqdm=False, **kw)
        return time.time() - t0

    def bench(context: int, n: int, loras=None) -> tuple[float, float]:
        prompts = [[rng.randrange(1000, 30000) for _ in range(context - DECODE)] for _ in range(n)]
        t1 = timed(prompts, 1, loras)
        t2 = timed(prompts, DECODE, loras)
        return rates(n, context, t1, t2)

    for context, n in SEQS.items():
        if context > a.max_model_len:
            continue
        pre, dec = bench(context, n)
        rows.append({"kind": "decode", "context": context, "adapters": 0, "tok_s": round(dec, 1)})
        if context == REF:
            rows.append({"kind": "prefill", "context": context, "adapters": 0, "tok_s": round(pre, 1)})
        print(json.dumps(rows[-1]), flush=True)
    reqs = [LoRARequest(f"a{i}", i + 1, p) for i, p in enumerate(a.adapters)]
    for k in (1, 8, 32):
        if k > len(reqs):
            continue
        n = SEQS[1024]
        _, dec = bench(1024, n, [reqs[i % k] for i in range(n)])
        rows.append({"kind": "decode", "context": 1024, "adapters": k, "tok_s": round(dec, 1)})
        print(json.dumps(rows[-1]), flush=True)
    result = {"rows": rows, "factors": factors(rows)}
    with open(a.out, "w") as fh:
        json.dump(result, fh, indent=1)
    print(json.dumps(result["factors"]))
    print("BENCH_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
