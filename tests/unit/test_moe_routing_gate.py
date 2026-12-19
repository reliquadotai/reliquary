"""The pure parts of ``scripts/moe_routing_gate.py``: windows, per-label numbers, the verdict, the attach_lora
loader. The GPU phases run on the pod only."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "moe_routing_gate.py"
SPEC = importlib.util.spec_from_file_location("moe_routing_gate", SCRIPT)
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)


def _rec(i, match=1.0, over=0, cells=100, tokens=10):
    return {"job_id": f"j-{i}", "index": 0, "match": match, "tokens": tokens, "cells_over": over, "cells": cells}


def test_window_ratios_slide_over_consecutive_sequences():
    assert gate.window_ratios([(1, 10), (0, 10), (3, 10)], 2) == [0.05, 0.15]
    assert gate.window_ratios([(1, 10)], 2) == []


def test_summarise_weights_the_match_by_tokens_and_names_the_worst():
    s = gate.summarise([_rec(0, 1.0, tokens=30), _rec(1, 0.9, over=1, tokens=10), _rec(2, 0.99)],
                       seq_floor=0.97, group_size=2)
    assert s["match"] == pytest.approx((30 + 9 + 9.9) / 50)
    assert s["under_floor"] == pytest.approx(1 / 3)
    assert s["worst"] == {"job_id": "j-1", "index": 0, "match": 0.9}
    assert (s["windows"], s["max_window_ratio"]) == (2, 0.005)
    assert (s["cells_over"], s["cells"]) == (1, 300)


def _summaries(**over):
    honest = gate.summarise([_rec(i) for i in range(16)], seq_floor=0.97, group_size=16)
    return {"base": honest, "a1": dict(honest, **over)}


def test_an_honest_run_passes():
    assert gate.gate_failures(_summaries(), [], mean_floor=0.98, seq_floor=0.97, group_threshold=0.003) == []


@pytest.mark.parametrize("over,fault,expected", [
    ({"under_floor": 1 / 16, "worst": {"job_id": "a1-3", "index": 1, "match": 0.95}}, None, "a1: 6.25% of sequences"),
    ({"max_window_ratio": 0.004}, None, "a1: window ratio 0.00400 > 0.003"),
    ({"windows": 0, "max_window_ratio": None, "sequences": 3}, None, "a1: no full window (3 sequences)"),
    ({"match": 0.5}, None, "mean match 0.7500 < 0.98"),
    ({}, "reveal a1-0/0: missed", "reveal a1-0/0: missed"),
])
def test_each_failure_is_named(over, fault, expected):
    failures = gate.gate_failures(_summaries(**over), [fault] if fault else [], mean_floor=0.98, seq_floor=0.97,
                                  group_threshold=0.003)
    assert any(f.startswith(expected) for f in failures), failures


def test_nothing_scored_fails():
    assert gate.gate_failures({}, [], mean_floor=0.98, seq_floor=0.97, group_threshold=0.003) == ["no sequence scored"]


def test_adapter_labels_are_unique():
    assert gate.adapter_labels(["/x/a1", "/y/a1", "/z/base", "/w/a2/"]) == ["a1", "a1-2", "base-2", "a2"]


def test_attach_lora_comes_from_a_file_when_the_module_is_missing(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "reliquary.lora.apply", None)     # import fails
    assert gate.load_attach_lora(None) is None
    lab = tmp_path / "apply.py"
    lab.write_text("def attach_lora(model, adapter_dir):\n    return lambda: ('detached', model, adapter_dir)\n")
    assert gate.load_attach_lora(str(lab))("m", "d")() == ("detached", "m", "d")


def test_a_work_directory_is_used_only_when_new_or_empty(tmp_path):
    assert gate.fresh_work_dir(tmp_path / "a" / "run1") == tmp_path / "a" / "run1"
    assert (tmp_path / "a" / "run1").is_dir()
    assert gate.fresh_work_dir(tmp_path / "a" / "run1") == tmp_path / "a" / "run1", "empty: reused"
    (tmp_path / "a" / "run1" / "jobs.db").write_text("")
    with pytest.raises(ValueError, match="not empty"):
        gate.fresh_work_dir(tmp_path / "a" / "run1")
    (tmp_path / "file").write_text("")
    with pytest.raises(ValueError, match="not empty"):
        gate.fresh_work_dir(tmp_path / "file")


def test_help_needs_no_gpu_stack():
    with pytest.raises(SystemExit) as exit_:
        gate.main(["--help"])
    assert exit_.value.code == 0
