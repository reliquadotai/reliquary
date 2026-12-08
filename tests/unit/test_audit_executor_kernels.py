"""The audit executor runs each Triton kernel at one fixed config: autotuning every new batch shape cost 5-31 s per
shape on Qwen3.8-27B's linear-attention (fla) kernels and cut a card's throughput 2-3x (bench 2026-12-08). Triton
needs a GPU driver to build a kernel, so a stand-in ``triton.runtime.autotuner`` plays its Autotuner here."""
from __future__ import annotations

import sys
import types

import pytest


@pytest.fixture
def fake_triton(monkeypatch):
    class Autotuner:
        def __init__(self, fn, arg_names, configs, *args, **kwargs):
            self.fn, self.configs, self.ran = fn, list(configs), []

        def run(self, *args, **kwargs):
            self.ran.append(list(self.configs))      # the configs it would benchmark
            return "ok"

    autotuner = types.ModuleType("triton.runtime.autotuner")
    autotuner.Autotuner = Autotuner
    runtime = types.ModuleType("triton.runtime")
    runtime.autotuner = autotuner
    triton = types.ModuleType("triton")
    triton.runtime = runtime
    for name, module in (("triton", triton), ("triton.runtime", runtime), ("triton.runtime.autotuner", autotuner)):
        monkeypatch.setitem(sys.modules, name, module)
    return Autotuner


def test_existing_and_later_autotuners_keep_their_first_config(fake_triton, monkeypatch):
    from reliquary.validator import corpus_audit_executor as ex

    monkeypatch.delenv(ex.AUTOTUNE_ENV, raising=False)
    before = fake_triton("k1", [], ["c1", "c2", "c3"])
    assert ex.pin_kernel_configs() is True
    assert before.run(1) == "ok" and before.ran == [["c1"]]
    later = fake_triton("k2", [], ["d1", "d2"])
    later.run(1)
    assert later.ran == [["d1"]]
    assert ex.pin_kernel_configs() is True       # idempotent: run wrapped once
    later.run(1)
    assert later.ran == [["d1"], ["d1"]]


def test_autotuning_can_be_kept(fake_triton, monkeypatch):
    from reliquary.validator import corpus_audit_executor as ex

    monkeypatch.setenv(ex.AUTOTUNE_ENV, "1")
    kernel = fake_triton("k", [], ["c1", "c2"])
    assert ex.pin_kernel_configs() is False
    kernel.run(1)
    assert kernel.ran == [["c1", "c2"]]


def test_no_triton_changes_nothing(monkeypatch):
    from reliquary.validator import corpus_audit_executor as ex

    monkeypatch.setitem(sys.modules, "triton.runtime.autotuner", None)   # import fails
    monkeypatch.delenv(ex.AUTOTUNE_ENV, raising=False)
    assert ex.pin_kernel_configs() is False
