"""GPU check of LoRA adapters under the forced draw, on the qwen4 vLLM build (LoRA market phase 0).

``generate`` runs base and every adapter mixed in one batch, then each alone, with the miner's routing returned;
it reports batch invariance and how many sequences differ from base (both informative: Qwen4 sequences diverge
with batch composition) and fails only when the engine refuses an adapter. ``audit`` recomputes every forced pick
on the HF model (BF16, fp32 head, the miner's routing replayed) with the sequence's adapter hooked on, gates the
match against the floor and the same run's base match, requires every adapter and draw to be covered, and replays
each adapter's tokens without it as a control: that match must miss the floor, or the adapter is not detectable.

    python scripts/lora_draw_check.py generate MODEL OUT.pt --adapters /data/adapters/a1 ... [--kv-cache-bytes B]
    python scripts/lora_draw_check.py audit MODEL OUT.pt

Prints DRAW_CHECK_GEN_OK / LORA_GATE_PASS and exits 0, or names the faults and exits 1.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

Key = tuple[str, int, int]          # (adapter name, "base" for none; prompt_idx; rollout)
BASE = "base"
RAND, CKPT = "6a" * 16, "qwen4-lora-check"
DRAWS = [("gumbel_max", {"t": 1.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0}),
         ("inverse_cdf", {"t": 0.6, "top_k": 20, "top_p": 0.95, "min_p": 0.0})]
TOPICS = ("the history of the printing press", "how a city water network is designed",
          "hash tables against balanced search trees, with code", "a training plan for a first half marathon",
          "how vaccines are tested", "the causes of the 1929 stock market crash",
          "three proofs that there are infinitely many primes", "the life cycle of a star")
STYLES = ("Explain {} to a curious teenager.", "Write a detailed technical note on {}.",
          "List ten surprising facts about {}.", "Write a short story that teaches {}.")


# ------------------------------------------------------------------ pure helpers


def split_targets(requested: tuple[str, ...], refused: set[str]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(the requested targets the engine accepts, the requested ones it refused), in request order."""
    return (tuple(t for t in requested if t not in refused), tuple(t for t in requested if t in refused))


def invariance(mixed: dict[Key, list[int]], alone: dict[Key, list[int]]) -> list[Key]:
    """Keys whose tokens alone differ from (or are missing in) the mixed batch."""
    return sorted(k for k, toks in alone.items() if mixed.get(k) != toks)


def adapter_effect(base: dict[int, list[int]], adapted: dict[int, list[int]]) -> float:
    """Share of the common sequences whose completion the adapter changed."""
    common = [k for k in adapted if k in base]
    return sum(base[k] != adapted[k] for k in common) / len(common) if common else 0.0


def coverage(stats: dict[str, dict[str, float]], adapters: set[str], draws: set[str]) -> list[str]:
    """Faults when base, an adapter or a draw has no audited token."""
    return [f"{n} {d}: no audited token" for n in sorted({BASE} | set(adapters)) for d in sorted(draws)
            if d not in stats.get(n, {})]


def control_gate(control: dict[str, dict[str, float]], floor: float = 0.98) -> list[str]:
    """An adapter's tokens replayed without it must miss the floor."""
    return [f"{n} {d}: match {m:.4f} without the adapter, not under the floor {floor}"
            for n, draws in sorted(control.items()) for d, m in sorted(draws.items()) if m >= floor]


def seq_summary(matches: list[float], floor: float = 0.97) -> dict:
    """Per-sequence match spread: count, worst, share under the per-sequence floor."""
    return {"n": len(matches), "min": round(min(matches), 4) if matches else None,
            "below": round(sum(m < floor for m in matches) / len(matches), 4) if matches else None}


def gate(stats: dict[str, dict[str, float]], base: dict[str, float], floor: float = 0.98,
         slack: float = 0.005) -> list[str]:
    fails = []
    for adapter, draws in sorted(stats.items()):
        for draw, match in sorted(draws.items()):
            if match < floor:
                fails.append(f"{adapter} {draw}: match {match:.4f} under the floor {floor}")
            elif draw in base and base[draw] - match > slack:
                fails.append(f"{adapter} {draw}: match {match:.4f} more than {slack} under base {base[draw]:.4f}")
    return fails


# ------------------------------------------------------------------ generate (vLLM, pod only)


def _prompts(tok, n: int) -> list[list[int]]:
    out = []
    for i in range(n):
        text = STYLES[(i // len(TOPICS)) % len(STYLES)].format(TOPICS[i % len(TOPICS)])
        r = tok.apply_chat_template([{"role": "user", "content": text}], tools=[], add_generation_prompt=True,
                                    tokenize=True, return_dict=True)
        x = r["input_ids"]
        out.append(list(x[0] if x and isinstance(x[0], list) else x))
    return out


def _refused_from(message: str, targets: tuple[str, ...]) -> set[str]:
    return {t for t in targets if t in message}


def generate(a: argparse.Namespace) -> int:
    os.environ.setdefault("VLLM_USE_V2_MODEL_RUNNER", "1")
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from reliquary.miner.vllm_generation import forced_draw_engine, forced_seed_extra_args
    _, processor = forced_draw_engine()
    adapters = {Path(p).name: str(Path(p).resolve()) for p in a.adapters}
    targets = tuple(sorted({t for p in adapters.values()
                            for t in json.loads((Path(p) / "adapter_config.json").read_text())["target_modules"]}))
    kv = {"kv_cache_memory_bytes": int(float(a.kv_cache_bytes))} if a.kv_cache_bytes else {}
    llm = LLM(model=a.model, trust_remote_code=True, max_model_len=a.max_model_len,
              gpu_memory_utilization=a.gpu_util, max_num_seqs=a.max_num_seqs,
              limit_mm_per_prompt={"image": 0, "video": 0}, enable_prefix_caching=True,
              enable_return_routed_experts=True, logits_processors=[processor],
              hf_overrides={"head_dtype": "float32"}, logprobs_mode="raw_logprobs",
              enable_lora=True, max_loras=max(1, len(adapters)), max_lora_rank=a.max_lora_rank, **kv)
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    ids = _prompts(tok, a.prompts)
    loras = {name: LoRARequest(name, i + 1, path) for i, (name, path) in enumerate(sorted(adapters.items()))}
    refused: dict[str, str] = {}
    for name, req in loras.items():          # load each adapter once; an engine refusal names its modules
        try:
            llm.generate([{"prompt_token_ids": ids[0]}], SamplingParams(max_tokens=1), lora_request=[req],
                         use_tqdm=False)
        except Exception as e:  # noqa: BLE001 - the engine's refusal is the finding
            refused[name] = str(e)[:500]
    live = [BASE] + [n for n in sorted(loras) if n not in refused]

    def run(names: list[str]) -> tuple[list[dict], float]:
        reqs, params, lrs, meta = [], [], [], []
        for name in names:
            for i, x in enumerate(ids):
                for r in range(a.rollouts):
                    draw, warp = DRAWS[r % len(DRAWS)]
                    ea = forced_seed_extra_args(randomness=RAND, prompt_idx=i, checkpoint_hash=CKPT,
                                                rollout_index=r, draw=draw, warp=warp)
                    reqs.append({"prompt_token_ids": x})
                    params.append(SamplingParams(temperature=0.0, max_tokens=a.max_tokens, extra_args=ea))
                    lrs.append(None if name == BASE else loras[name])
                    meta.append((name, i, r, draw, warp))
        t0 = time.time()
        outs = llm.generate(reqs, params, lora_request=lrs, use_tqdm=False)
        dt = time.time() - t0
        seqs = []
        for (name, i, r, draw, warp), o in zip(meta, outs):
            c = o.outputs[0]
            routed = c.routed_experts
            seqs.append({"adapter": name, "prompt": ids[i], "prompt_idx": i, "rollout": r, "draw": draw,
                         "warp": warp, "completion": list(c.token_ids),
                         "routed": None if routed is None else torch.from_numpy(routed.astype("uint8"))})
        return seqs, dt

    mixed, dt = run(live)
    alone: list[dict] = []
    for name in live:
        alone += run([name])[0]
    toks = lambda seqs: {(s["adapter"], s["prompt_idx"], s["rollout"]): s["completion"] for s in seqs}
    faults = invariance(toks(mixed), toks(alone))
    base = {(s["prompt_idx"], s["rollout"]): s["completion"] for s in mixed if s["adapter"] == BASE}
    effect = {n: adapter_effect(base, {(s["prompt_idx"], s["rollout"]): s["completion"]
                                       for s in mixed if s["adapter"] == n}) for n in live if n != BASE}
    torch.save({"rand": RAND, "ckpt": CKPT, "adapters": {n: adapters[n] for n in live if n != BASE},
                "seqs": mixed}, a.out)
    ntok = sum(len(s["completion"]) for s in mixed)
    accepted, refused_targets = split_targets(targets, set().union(*(_refused_from(m, targets)
                                                                    for m in refused.values())))
    report = {"tokens": ntok, "s": round(dt, 1), "tok_s": round(ntok / dt), "refused_adapters": refused,
              "accepted_targets": accepted, "refused_targets": refused_targets,
              "invariance_faults": len(faults), "first_faults": faults[:5],
              "effect": {k: round(v, 3) for k, v in effect.items()}}
    print(json.dumps(report), flush=True)
    bad = [f"{n} refused" for n in refused]
    print("DRAW_CHECK_GEN_OK" if not bad else "DRAW_CHECK_GEN_FAIL " + "; ".join(bad))
    return 0 if not bad else 1


# ------------------------------------------------------------------ audit (HF, pod only)


def _patch_routers(model) -> dict:
    """The miner's routing replayed: each TopKRouter's top-k replaced by the recorded experts (t28/audit.py)."""
    import torch
    import torch.nn.functional as F
    rt = {"rows": None, "layer": 0}

    def router_forward(self, hidden_states):
        h = hidden_states.reshape(-1, self.hidden_dim)
        logits = F.linear(h, self.weight)
        probs = torch.softmax(logits, dtype=torch.float, dim=-1)
        _, idx = torch.topk(probs, self.top_k, dim=-1)
        layer = rt["layer"]
        rt["layer"] += 1
        if rt["rows"] is not None:
            rows = rt["rows"][:, layer].to(h.device).long()
            idx = idx.clone()
            idx[:rows.shape[0]] = rows
        val = probs.gather(1, idx)
        if getattr(self, "norm_topk_prob", True):
            val = val / val.sum(dim=-1, keepdim=True)
        return logits, val.to(hidden_states.dtype), idx

    for m in model.modules():
        if type(m).__name__.endswith("TopKRouter"):
            m.forward = router_forward.__get__(m)
    return rt


def audit(a: argparse.Namespace) -> int:
    import torch
    from transformers import AutoModelForCausalLM
    from reliquary.environment.forced_sampling import pick_rows, u_at
    from reliquary.lora.apply import attach_lora
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda",
                                                 trust_remote_code=True, attn_implementation="sdpa").eval()
    head_w = model.lm_head.weight.detach().float()
    model.lm_head = torch.nn.Identity()
    rt = _patch_routers(model)
    g = torch.load(a.out, weights_only=False)
    acc: dict[str, dict[str, list[float]]] = {}
    per_seq: dict[str, list[dict]] = {}
    passes = [(n, n) for n in sorted({s["adapter"] for s in g["seqs"]})]
    passes += [(f"{n}:control", n) for n, _ in passes if n != BASE]       # adapter tokens, no adapter
    for name, src in passes:
        hooked = name == src and name != BASE
        detach = attach_lora(model, Path(g["adapters"][name])) if hooked else (lambda: None)
        for s in (s for s in g["seqs"] if s["adapter"] == src):
            p, c = s["prompt"], s["completion"]
            rt["rows"], rt["layer"] = s["routed"], 0
            with torch.no_grad():
                h = model(input_ids=torch.tensor([p + c], device="cuda"), use_cache=False).logits[0]
            logits = h[len(p) - 1:len(p) - 1 + len(c)].float() @ head_w.T
            us = [u_at(g["rand"], s["prompt_idx"], g["ckpt"], s["rollout"], t) for t in range(len(c))]
            w = s["warp"]
            picks = pick_rows(logits, us, draw=s["draw"], t=w["t"], top_k=w["top_k"], top_p=w["top_p"],
                              min_p=w["min_p"])
            hit = (picks.cpu() == torch.tensor(c)).float().sum().item()
            if c:
                per_seq.setdefault(name, []).append(
                    {"draw": s["draw"], "prompt_idx": s["prompt_idx"], "rollout": s["rollout"],
                     "match": hit / len(c), "len": len(c)})
            x = acc.setdefault(name, {}).setdefault(s["draw"], [0.0, 0.0])
            x[0] += hit
            x[1] += len(c)
        detach()
    stats = {n: {d: v[0] / v[1] for d, v in draws.items() if v[1]} for n, draws in acc.items()}
    print(json.dumps({n: {d: round(m, 4) for d, m in draws.items()} for n, draws in stats.items()}))
    Path(str(a.out) + ".seqs.json").write_text(json.dumps(per_seq))
    print(json.dumps({"per_seq": {n: seq_summary([r["match"] for r in rows]) for n, rows in sorted(per_seq.items())
                                  if not n.endswith(":control")}}))
    draws = {d for d, _ in DRAWS}
    control = {n.split(":")[0]: d for n, d in stats.items() if n.endswith(":control")}
    main_ = {n: d for n, d in stats.items() if not n.endswith(":control")}
    fails = coverage(main_, set(g["adapters"]), draws)
    fails += gate({n: d for n, d in main_.items() if n != BASE}, main_.get(BASE, {}))
    fails += control_gate(control)
    print("LORA_GATE_PASS" if not fails else "LORA_GATE_FAIL\n" + "\n".join(fails))
    return 0 if not fails else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("model")
    g.add_argument("out")
    g.add_argument("--adapters", nargs="+", required=True)
    g.add_argument("--prompts", type=int, default=32)
    g.add_argument("--rollouts", type=int, default=2)
    g.add_argument("--max-tokens", type=int, default=1536)
    g.add_argument("--max-model-len", type=int, default=16384)
    g.add_argument("--max-num-seqs", type=int, default=256)
    g.add_argument("--max-lora-rank", type=int, default=32)
    g.add_argument("--gpu-util", type=float, default=0.88)
    g.add_argument("--kv-cache-bytes", default=None)
    au = sub.add_parser("audit")
    au.add_argument("model")
    au.add_argument("out")
    a = ap.parse_args(argv)
    return generate(a) if a.cmd == "generate" else audit(a)


if __name__ == "__main__":
    sys.exit(main())
