import asyncio
from types import SimpleNamespace




CATALOG_CARD = {"source_kind": "catalog", "source": "reliquary_dapo_math_v1", "split": "train",
                "index_range": [0, 3], "set_id": "dapo-train-slice",
                "disjointness": {"external_benchmark": False, "held_out": []}}


def obs(contract, row, group, rewards, generation="verified"):
    return {"schema": "prompt-observation/v1", "context_sha256": contract.context_sha256, "row_id": row,
            "group_id": group, "expected_samples": 2, "sample_ids": ["s0", "s1"], "rewards_bps": rewards,
            "tokens": [1, 1], "window": 0, "source_sha256": "e" * 64,
            "verification": {"generation": generation, "sampling": "unverified", "grading": "graded"}}


# Every card is a catalog training slice EXCEPT for the one field under test, so each case
# can only be refused by the rule it names.


SLIPPING_FORMS = [
    "princeton-nlp/SWE-bench_Verified", "SWE-bench Verified", "swe-bench", "swe-bench-lite", "swebench",
    "MMLU Pro", "terminalbench", "aimev2", "livecodebenchv6", "gpqadiamond", "Idavidrein/gpqa",
    "AIME_2025", "aime25", "LiveCodeBench/code_generation_lite", "TIGER-Lab/MMLU-Pro", "gorilla-llm/BFCL_v3",
    "allenai/IFBench_test", "sierra-research/tau2-bench", "tau-bench", "SWEBenchVerified", "lcb-v5",
    "AIMEI", "AIMEII", "AIME_I", "aime-ii", "aimei",
    "MathArena/hmmt_feb_2026", "hmmt-feb-2026", "openai/graphwalks", "graph_walks", "openai/mrcr", "mrcr_v2",
    "cais/hle-diamond", "hle", "hle-diamond-text-det", "HumanitysLastExam",
]
LEGIT_TRAIN_NAMES = [
    "nvidia/OpenMathInstruct-2", "agentica-org/DeepScaleR-Preview-Dataset", "open-r1/codeforces",
    "PrimeIntellect/verifiable-math-problems", "allenai/tulu-3-sft-mixture", "claimed-rows", "paid-ament",
    "mainstream-slice", "xaime-slice", "ugpqa", "tau2x", "gpqas", "HuggingFaceH4/ultrafeedback_binarized",
    "airbnb/listings", "aimed-dataset", "aimeiser", "aimeinc", "AI-MO/NuminaMath-CoT", "terminal-sessions-train",
    "handle-rows", "while-loops", "hlek", "graph-reasoning",
]


# Checked-in copy of the 7 tasksets of reliquary-environments benchmarks/heldout/configs (CI has no checkout).
TASKSET_IDS = ["aime25", "aime26", "bfcl-v3", "gpqa", "ifbench", "livecodebench", "mmlu-pro"]


def _collect(verdicts):
    records = SimpleNamespace(
        list_verdict_ids=lambda job: asyncio.sleep(0, result=list(verdicts)),
        read_verdict=lambda job, sid: asyncio.sleep(0, result=verdicts[sid]),
        read_submission=lambda job, sid: asyncio.sleep(0, result={"prompt_index": 0, "completions": ["c"]}))
    from reliquary.eval.grading import collect_job_records
    return asyncio.run(collect_job_records(SimpleNamespace(job_id="j"), records, include_generation_status=True))


def test_generation_status_under_partial_audit():
    verdicts = {"s1": {"passed": True, "audited": True, "hotkey": "h1"},
                "s2": {"passed": True, "audited": False, "hotkey": "h2"},
                "s3": {"passed": True, "hotkey": "h3"}}   # no key: predates sampling, counts as audited
    result = _collect(verdicts)
    assert result["generation_status"] == "sampled" and result["generation_verified"] is False  # R11
    verdicts["s2"]["audited"] = True
    result = _collect(verdicts)
    assert result["generation_status"] == "verified" and result["generation_verified"] is True
    verdicts["s4"] = {"passed": False, "audited": True, "hotkey": "h2"}
    verdicts["s2"]["audited"] = False
    result = _collect(verdicts)
    assert result["generation_status"] == "unverified" and result["generation_verified"] is False
