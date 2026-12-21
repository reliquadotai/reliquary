"""The forced draw's single-pass stats (``training._draw_stats``) against the four-tensor computation they replace,
and the picks' independence from the stats pass (2026-10-23)."""

import pytest
import torch

from reliquary.validator import verifier  # noqa: E402

THRESHOLD = 0.99


def _settings(draw):
    return verifier.DrawSettings(draw=draw, t=1.0, top_k=0, top_p=1.0, stochastic_threshold=THRESHOLD,
                                 boundary_epsilon=0.0)


def _logits(n=96, vocab=4099, seed=0):
    gen = torch.Generator().manual_seed(seed)
    scale = torch.linspace(0.1, 40.0, n)[:, None]           # flat rows to near-deterministic ones
    x = torch.randn(n, vocab, generator=gen) * scale
    x[::7, ::5] = float("-inf")                                # some masked vocab entries
    return x


def test_the_fp32_head_weight_cache_is_off_on_cpu_and_by_switch(monkeypatch):
    w = torch.randn(8, 4).to(torch.bfloat16)
    assert verifier.fp32_head_weight(w) is None                  # not a CUDA weight: nothing to cache
    monkeypatch.setenv("RELIQUARY_FP32_HEAD_WEIGHT_CACHE", "0")
    assert verifier.fp32_head_weight(w) is None
    rows = torch.randn(3, 4).to(torch.bfloat16)
    assert torch.equal(verifier.fp32_head_matmul(rows, w, weight_fp32=w.float()), rows.float() @ w.float().T)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")
def test_the_cached_fp32_weight_gives_the_same_logits_on_cuda():
    gen = torch.Generator(device="cuda").manual_seed(4)
    w = torch.randn(4096, 512, generator=gen, device="cuda").to(torch.bfloat16)
    rows = torch.randn(64, 512, generator=gen, device="cuda").to(torch.bfloat16)
    w32 = verifier.fp32_head_weight(w)
    if w32 is None:
        pytest.skip("this torch has mm(out_dtype): no cast to cache")
    assert torch.equal(verifier.fp32_head_matmul(rows, w, weight_fp32=w32), verifier.fp32_head_matmul(rows, w))
