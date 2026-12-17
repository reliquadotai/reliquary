"""The family data. Shapes and revisions read from HF config.json on 2026-12-14."""
from __future__ import annotations

from reliquary.models.spec import Base, Family, LoraSpec, RlFit, Shape

_R = "renderers:qwen38@"
_CTX = 65536
_T1 = ("H100", "H200", "B200")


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
    ),
    Family(
        "qwen3.8-27b", "Qwen3.8 27B", "Qwen3_5ForConditionalGeneration", Shape(5120, 64, None), 27, 27,
        (Base("Qwen/Qwen3.8-27B", "37561816e66b5b9153b1b64c10968c18c1e6f4a0", "qwen3.8-27B"),),
        _tasks(("batch", "eval", "agentic"), ("rl_lora", "rl_full")), _R,
        (_fit("H200", 8, 8, 30_800_000, True),),
        LoraSpec(("H200", "B200"), 2, 32, "qwen3_8_xhigh_reasoning", "qwen3_8_disable_thinking"),
    ),
    Family(
        "qwen3.5-4b", "Qwen3.5 4B", "Qwen3_5ForConditionalGeneration", Shape(2560, 32, None), 4, 4,
        (Base("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", "qwen3.5-4B"),),
        _tasks((), ("batch", "eval", "agentic", "rl_full")), _R,
        (
            _fit("H200", 2, 2, 28_080_000, True), _fit("H200", 4, 2, 50_500_000),
            _fit("H200", 8, 2, 91_000_000), _fit("H100", 4, 4, 28_800_000), _fit("H100", 8, 4, 52_000_000),
        ),
        None,
    ),
    Family(
        "qwen3-8b", "Qwen3 8B", "Qwen3ForCausalLM", Shape(4096, 36, None), 8, 8,
        (Base("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218", "qwen3-8B"),),
        _tasks((), ("batch", "eval", "rl_lora")), None, (),
        LoraSpec(_T1, 1, 32, "qwen3", "qwen3_disable_thinking"),
    ),
    Family(
        "qwen3-4b-base", "Qwen3 4B Base", "Qwen3ForCausalLM", Shape(2560, 36, None), 4, 4,
        (Base("Qwen/Qwen3-4B-Base", "906bfd4b4dc7f14ee4320094d8b41684abff8539", None),),
        _tasks((), ("batch", "eval")), None, (), None,
    ),
    Family(
        "gemma4-31b", "Gemma 4 31B", "Gemma4ForConditionalGeneration", Shape(5376, 60, None), 31, 31,
        (Base("google/gemma-4-31b-it", "842da3794eaa0b77d5f08bae87a17459d91ff475", None),),
        _tasks((), ("batch", "eval")), None, (), None,
    ),
    Family(
        "qwen3.5-35b-a3b", "Qwen3.5 35B A3B", "Qwen3_5MoeForConditionalGeneration", Shape(2048, 40, 256), 35, 3,
        (
            Base("Qwen/Qwen3.5-35B-A3B", "2508b2437e382c605eb0fc52b83f5545960f6b4a", "qwen3.5-35B-A3B"),
            Base("Qwen/Qwen3.6-35B-A3B", "345d467b117d1fd5eda9b879a5988de9ae5f47a7", "qwen3.5-35B-A3B"),
        ),
        _tasks((), ("batch", "eval", "agentic")), _R, (), None,
    ),
    Family(
        "qwen3-30b-a3b", "Qwen3 30B A3B", "Qwen3MoeForCausalLM", Shape(2048, 48, 128), 30, 3,
        (Base("Qwen/Qwen3-30B-A3B", "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39", None),),
        _tasks((), ("batch", "eval")), None, (), None,
    ),
)
