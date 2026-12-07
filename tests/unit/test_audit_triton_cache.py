"""scripts/audit_triton_cache.py names a model's Triton cache the way docker/audit-boot.sh fetches it."""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("audit_triton_cache", ROOT / "scripts" / "audit_triton_cache.py")
triton_cache = importlib.util.module_from_spec(spec)
spec.loader.exec_module(triton_cache)

REV = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"


def test_cache_path():
    assert triton_cache.cache_path("Qwen/Qwen3.5-9B", REV, "9.0") == f"triton/Qwen/Qwen3.5-9B@{REV}/sm90.tar.zst"
    assert triton_cache.cache_path("Qwen/Qwen3.8-27B", REV, "10.0") == f"triton/Qwen/Qwen3.8-27B@{REV}/sm100.tar.zst"


def test_the_boot_script_fetches_the_same_path():
    boot = (ROOT / "docker" / "audit-boot.sh").read_text()
    assert 'triton_file="triton/${model_repo}@${model_rev}/sm${cap}.tar.zst"' in boot
    assert "tr -d '. '" in boot      # "9.0" -> "90", as cache_path
