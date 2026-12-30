"""The family data. Shapes and revisions read from HF config.json on 2026-12-14 (Qwen4: 2026-12-18).

Launch catalogue (2026-12-17): Qwen3.5 9B and Qwen3.8 27B; Qwen4 (2026-12-19): batch, eval and LoRA RL; agentic
under native@1 (2026-12-22). The other families are closed to new work; their code stays, and running jobs finish."""
from __future__ import annotations

from reliquary.models.spec import Base, Family, LoraSpec, MarketFactors, MoeAudit, RlFit, Shape

_R = "renderers:qwen38@"
_CTX = 65536
_T1 = ("H100", "H200", "B200")
_THINK = (248068, 248069)
QWEN4_LORA_TARGETS = (
    *(f"self_attn.{m}_proj" for m in "qkvo"),
    *(f"linear_attn.{m}" for m in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj")),
    *(f"shared_expert.{m}_proj" for m in ("gate", "up", "down")),
)


def _tasks(open_=(), early=()):
    from reliquary.models.spec import TASKS

    return {t: "open" if t in open_ else "early_access" if t in early else "closed" for t in TASKS}


def _fit(gpu, n, tp, tph, measured=False):
    return RlFit(gpu, n, tp, _CTX, tph, measured)


FAMILIES: tuple[Family, ...] = (
    Family(
        "qwen3.5-9b", "Qwen3.5 9B", "Qwen3_5ForConditionalGeneration", Shape(4096, 32, None), 9, 9,
        (Base("Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a", "qwen3.5-9B"),),
        _tasks(("batch", "eval", "agentic", "rl_lora"), ("rl_full",)), _R,
        (_fit("H200", 8, 4, 75_000_000, True), _fit("H200", 4, 4, 50_000_000), _fit("H100", 8, 4, 70_000_000)),
        LoraSpec(_T1, 1, 32, "qwen3_5", "qwen3_5_disable_thinking"),
        think_ids=_THINK,
    ),
    Family(
        "qwen3.8-27b", "Qwen3.8 27B", "Qwen3_5ForConditionalGeneration", Shape(5120, 64, None), 27, 27,
        (Base("Qwen/Qwen3.8-27B", "37561816e66b5b9153b1b64c10968c18c1e6f4a0", "qwen3.8-27B"),),
        _tasks(("batch", "eval", "agentic"), ("rl_lora", "rl_full")), _R,
        (_fit("H200", 8, 8, 30_800_000, True),),
        LoraSpec(("H200", "B200"), 2, 32, "qwen3_8_xhigh_reasoning", "qwen3_8_disable_thinking"),
        think_ids=_THINK,
    ),
    Family(
        "qwen3.5-4b", "Qwen3.5 4B", "Qwen3_5ForConditionalGeneration", Shape(2560, 32, None), 4, 4,
        (Base("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", "qwen3.5-4B"),),
        _tasks(), _R,
        (
            _fit("H200", 2, 2, 28_080_000, True), _fit("H200", 4, 2, 50_500_000),
            _fit("H200", 8, 2, 91_000_000), _fit("H100", 4, 4, 28_800_000), _fit("H100", 8, 4, 52_000_000),
        ),
        None,
    ),
    Family(
        "qwen3-8b", "Qwen3 8B", "Qwen3ForCausalLM", Shape(4096, 36, None), 8, 8,
        (Base("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218", "qwen3-8B"),),
        _tasks(), None, (),
        LoraSpec(_T1, 1, 32, "qwen3", "qwen3_disable_thinking"),
    ),
    Family(
        "qwen3-4b-base", "Qwen3 4B Base", "Qwen3ForCausalLM", Shape(2560, 36, None), 4, 4,
        (Base("Qwen/Qwen3-4B-Base", "906bfd4b4dc7f14ee4320094d8b41684abff8539", None),),
        _tasks(), None, (), None,
    ),
    Family(
        "gemma4-31b", "Gemma 4 31B", "Gemma4ForConditionalGeneration", Shape(5376, 60, None), 31, 31,
        (Base("google/gemma-4-31b-it", "842da3794eaa0b77d5f08bae87a17459d91ff475", None),),
        _tasks(), None, (), None,
    ),
    Family(
        "qwen3.5-35b-a3b", "Qwen3.5 35B A3B", "Qwen3_5MoeForConditionalGeneration", Shape(2048, 40, 256), 35, 3,
        (
            Base("Qwen/Qwen3.5-35B-A3B", "2508b2437e382c605eb0fc52b83f5545960f6b4a", "qwen3.5-35B-A3B"),
            Base("Qwen/Qwen3.6-35B-A3B", "345d467b117d1fd5eda9b879a5988de9ae5f47a7", "qwen3.5-35B-A3B"),
        ),
        _tasks(), _R, (), None,
    ),
    Family(
        "qwen3-30b-a3b", "Qwen3 30B A3B", "Qwen3MoeForCausalLM", Shape(2048, 48, 128), 30, 3,
        (Base("Qwen/Qwen3-30B-A3B", "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39", None),),
        _tasks(), None, (), None,
    ),
    Family(
        "qwen4-35b-a3b", "Qwen4 35B A3B", "Qwen4MoeForConditionalGeneration", Shape(2048, 40, 256), 35, 3,
        (Base("Qwen/Qwen4-35B-A3B", "c93e56b88723044caa5fb44d752795e41f7a0cc8", "qwen4-35B-A3B"),),
        # Turns rendered by the harness's own qwen4 module, under native@1 only (agentic.renderers)
        _tasks(("batch", "eval", "agentic", "rl_lora")), "reliquary-harness:qwen4@", (),
        # EP2 on 2 H200: on one H200 (a ~114 GB base) a managed run filled the card and its trainer died at step 11
        # (OOM, 2026-12-20); two hold the experts in halves. 65536 tokens per GPU with fused log-probs on the Miles
        # commit of Dockerfile.trainer-miles-qwen4 (reliquadotai/miles#9, layer inputs no longer pinned through the
        # backward): one 65536-token datum peaked at 119.7 GB per card (2026-12-29), 38.9 GB idle. TP stays 1: TP2
        # turns on sequence parallel, which the routing stats refuse.
        LoraSpec(("H200",), 1, 32, "reliquary_qwen4", "reliquary_qwen4_disable_thinking", native_targets="attn,mlp",
                allowed_targets=QWEN4_LORA_TARGETS, gateway_context=65536, ep=2, log_probs_backend="fused",
                vision_provider="miles_plugins.models.qwen3_8_next.model_provider.get_qwen3_8_next_mm_model_provider"),
        stack="qwen4",
        moe_audit=MoeAudit(
            # Room for FP8 weights on the base model: 1,000 prompts of 127 real orders replayed (2026-12-30), refused:
            # bf16 0 %, FP8 0.1 %, GPTQ 4-bit 21 %, NVFP4 45 %. FP8's match goes from 0.986 (evaluations) to 0.96
            # (some generation orders). Routing cells over, in windows of 16: FP8 at most 1.44 %, GPTQ
            # 4-bit at least 2.0 %, NVFP4 at least 9 %.
            replay=True, draw_floor=0.95, base_draw_floor=0.93, base_gap_tolerance=20.0,
            base_far_rate=0.002,
            inv_epsilon=0.1, group_size=16, group_threshold=0.0150, top_k=8,
            calibrated_on="2026-12-16 H200: replay match 0.992; V2 forced-draw trace 2026-12-18; "
                          "rank-32 adapters worst 0.960 (2026-12-18); multi-turn episodes to 60k (2026-12-19)",
            group_min_rows=32768, group_early_factor=2.0,
        ),
        # 1x H200, full batches, no prefix cache (LoRA market phase 0, 2026-12-18)
        market_factors=MarketFactors((8192, 32768, 65536), (1.00, 2.05, 3.06, 5.45), 0.076),
        lora_published_vllm_form=True,
        think_ids=_THINK,
    ),
)
