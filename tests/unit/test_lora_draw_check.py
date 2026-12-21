"""Pure helpers of scripts/lora_draw_check.py (the GPU paths run on the pod)."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "lora_draw_check.py"
_spec = importlib.util.spec_from_file_location("lora_draw_check", SCRIPT)
ldc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ldc)


def test_split_targets_reports_refused_modules():
    accepted, refused = ldc.split_targets(("q_proj", "experts", "o_proj"), {"experts", "unrelated"})
    assert accepted == ("q_proj", "o_proj")
    assert refused == ("experts",)


def test_invariance_lists_differing_keys_only():
    mixed = {("a1", 0, 0): [1, 2, 3], ("a1", 1, 0): [4, 5], ("base", 0, 0): [9]}
    alone = {("a1", 0, 0): [1, 2, 3], ("a1", 1, 0): [4, 6], ("base", 0, 0): [9]}
    assert ldc.invariance(mixed, alone) == [("a1", 1, 0)]


def test_invariance_counts_a_missing_mixed_key():
    assert ldc.invariance({}, {("a1", 0, 0): [1]}) == [("a1", 0, 0)]


def test_adapter_effect_counts_differing_sequences():
    base = {0: [1, 2], 1: [3, 4], 2: [5], 3: [6]}
    adapted = {0: [1, 2], 1: [3, 7], 2: [8], 3: [6]}
    assert ldc.adapter_effect(base, adapted) == 0.5


def test_gate_passes_within_floor_and_slack():
    assert ldc.gate({"a1": {"gumbel_max": 0.991}}, {"gumbel_max": 0.993}) == []


def test_gate_fails_below_floor():
    fails = ldc.gate({"a1": {"gumbel_max": 0.975}}, {"gumbel_max": 0.976})
    assert len(fails) == 1 and "a1" in fails[0] and "floor" in fails[0]


def test_gate_fails_past_slack_from_base():
    fails = ldc.gate({"a1": {"gumbel_max": 0.981}}, {"gumbel_max": 0.993})
    assert len(fails) == 1 and "base" in fails[0]


def test_help_runs_without_vllm():
    out = subprocess.run([sys.executable, str(SCRIPT), "--help"], capture_output=True, text=True)
    assert out.returncode == 0 and "generate" in out.stdout


def test_coverage_fails_without_base():
    stats = {"a1": {"gumbel_max": 0.99}}
    assert any("base" in f for f in ldc.coverage(stats, {"a1"}, {"gumbel_max"}))


def test_coverage_fails_on_a_missing_adapter_or_draw():
    stats = {"base": {"gumbel_max": 0.99, "inverse_cdf": 0.99}, "a1": {"gumbel_max": 0.99}}
    fails = ldc.coverage(stats, {"a1", "a2"}, {"gumbel_max", "inverse_cdf"})
    assert any("a2" in f for f in fails) and any("a1" in f and "inverse_cdf" in f for f in fails)


def test_coverage_passes_when_complete():
    stats = {"base": {"gumbel_max": 0.99}, "a1": {"gumbel_max": 0.99}}
    assert ldc.coverage(stats, {"a1"}, {"gumbel_max"}) == []


def test_control_fails_when_the_adapter_is_not_detectable():
    # an adapter's tokens replayed without it must miss the floor, or the audit cannot tell it was applied
    fails = ldc.control_gate({"a1": {"gumbel_max": 0.985}, "a2": {"gumbel_max": 0.70}})
    assert len(fails) == 1 and "a1" in fails[0]


def test_seq_summary_reports_min_and_share_below():
    s = ldc.seq_summary([1.0, 0.99, 0.96, 0.5], floor=0.97)
    assert s == {"n": 4, "min": 0.5, "below": 0.5}
