"""Factor derivation of scripts/work_unit_bench.py (the bench itself runs on the pod)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "work_unit_bench.py"
_spec = importlib.util.spec_from_file_location("work_unit_bench", SCRIPT)
wub = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(wub)


def _rows():
    return [{"kind": "decode", "context": 1024, "adapters": 0, "tok_s": 6000.0},
            {"kind": "decode", "context": 8192, "adapters": 0, "tok_s": 4000.0},
            {"kind": "decode", "context": 32768, "adapters": 0, "tok_s": 2000.0},
            {"kind": "decode", "context": 65536, "adapters": 0, "tok_s": 1000.0},
            {"kind": "decode", "context": 131072, "adapters": 0, "tok_s": 500.0},
            {"kind": "decode", "context": 1024, "adapters": 8, "tok_s": 4800.0},
            {"kind": "prefill", "context": 8192, "adapters": 0, "tok_s": 40000.0}]


def test_factors_from_rows():
    f = wub.factors(_rows())
    assert f["f"] == {"<=8k": 1.0, "8k-32k": 2.0, "32k-64k": 4.0, ">64k": 8.0}
    assert f["g"] == pytest.approx(0.1)
    assert f["skipped"] == []


def test_factors_skip_missing_buckets():
    rows = [r for r in _rows() if r["context"] != 131072]
    f = wub.factors(rows)
    assert ">64k" not in f["f"] and f["skipped"] == [">64k"]


def test_lora_overhead_ratio():
    assert wub.factors(_rows())["lora_overhead"] == {"8": pytest.approx(1.25)}


def test_zero_rates_are_skipped_not_divided():
    rows = _rows() + [{"kind": "decode", "context": 1024, "adapters": 32, "tok_s": 0.0}]
    rows = [r if r["context"] != 32768 else {**r, "tok_s": 0.0} for r in rows]
    f = wub.factors(rows)
    assert "8k-32k" in f["skipped"] and "32" not in f["lora_overhead"]


def test_rates_refuse_a_decode_time_not_above_prefill():
    assert wub.rates(4, 1024, 1.0, 3.0) == (4 * (1024 - wub.DECODE) / 1.0, 4 * (wub.DECODE - 1) / 2.0)
    with pytest.raises(ValueError):
        wub.rates(4, 1024, 2.0, 2.0)
