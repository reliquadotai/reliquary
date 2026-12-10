"""Protocol-fixed sampler shared by miner (generation) and validator (verification).

The per-position draw is a public deterministic function of window randomness, so
there is exactly one legal generation per (miner, prompt, rollout, window). A rollout
not generated from this draw is detectable by teacher-forced consistency.

Two draws, chosen by the profile's ``sampling.draw``; both read the same public uniform
``u_t`` per completion position (``u_at``, or a public seed pool's ``uniform``), so the
stream identity, its plumbing and its domain are shared:

* ``inverse_cdf`` (every profile before v10): the first token whose cumulative warped
  probability, in vocabulary order, exceeds ``u_t``.
* ``gumbel_max``: ``argmax_v (logit_v / T + G_v)`` over the warp's support (``Warp``,
  ``warp_support``: top-k, then top-p over the top-k set, then min-p), an exact sample of the
  warped distribution; a profile's draw (RL) is the identity warp, T=1 over the raw logits,
  and only a job's draw (``corpus.eval_draw``) names another. The
  noise ``G_v = -log(-log U_v)`` comes from the 53-bit integer

      key_t = int(u_t * 2**64) mod 2**64              (as a two's-complement int64)
      x     = key_t * 0x9E3779B97F4A7C15 + v * 0xBF58476D1CE4E5B9      (mod 2**64)
      x     = (x ^ x >> 30) * 0xBF58476D1CE4E5B9;  x = (x ^ x >> 27) * 0x94D049BB133111EB
      x     = x ^ x >> 31                            (logical shifts, mod 2**64)
      m     = x >> 11                                (U_v = (m + 0.5) / 2**53, in (0, 1))

  and is computed in float32, every operation an IEEE round-to-nearest +, -, *, / (no
  fused multiply-add) so it has the same bits on every device, CPU included:

      q     = 2m + 1  if m < 2**52  else  2**54 - 2m - 1      (exact, odd, < 2**53)
      t     = (f(q >> 36) * 2**36 + f(q >> 18 & 0x3FFFF) * 2**18 + f(q & 0x3FFFF)) * 2**-54
              (each 18-bit limb exact in float32, summed high to low; t ~ U or 1 - U)
      E     = -logf(t)                             if m < 2**52     (-log U, U < 1/2)
      E     = -(logf(x) + c / x),  x = 1 - t,  c = (-t) - (x - 1)   otherwise
              (-log1p(-(1 - U)): c is x's exact rounding error, so E keeps full relative
              precision as U -> 1, where the winning tokens are decided)
      G_v   = -logf(E)

  with ``logf`` the musl/fdlibm float32 log written in those operations (``_logf``, < 1 ulp
  but not correctly rounded; its exact formula is the definition). ``u_t`` is a float64
  with at most 53 significant bits of the sha256 it came from, so ``key_t`` is that value
  scaled exactly and the key is a function of the public stream only. The score
  ``logit_v + G_v`` is a float32 sum (bf16/fp16 logits are upcast exactly) and the first
  index wins a tie. ``gumbel_argmax_reference`` is the chunked torch definition (CPU
  oracle); ``gumbel_kernel`` computes the same bits in one fused Triton pass and is what
  ``pick_rows`` runs on CUDA. Against the previous float64 noise the picks disagree on 1
  of 8.5 * 10**6 measured rows (H100, gaussian and 9B logits, 2026-10-16; a float64 score
  gap of 2e-7), and the float32 recipe is more exact in the tail (the float64 ``(m + 0.5) / 2**53`` rounded to
  1.0 at ``m = 2**53 - 1`` and gave ``G = inf``).

  Unlike the inverse CDF, the pick does not depend on a cumulative sum in vocabulary
  order: a logit error on token ``a`` can move it only if ``a`` is the winner or the
  runner-up (measured honest match 0.986 against 0.945 on four card types).
"""
from __future__ import annotations

import hashlib
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass

import torch

from reliquary.constants import FORCED_SEED_DOMAIN


# Vocabulary-wide float32 transforms create several temporary tensors per row
# (softmax, sort values/indices, CDF, and scatter output). Bound the source
# matrix for each pass so long completions cannot consume the entire GPU.
_DIAGNOSTIC_FLOAT_WORKSPACE_BYTES = 256 * 1024 * 1024
# A warped draw holds ~8 float32 [rows, V] copies per chunk: under the 256 MiB budget that is 33
# rows at a 248k vocab, thousands of chunks per lease, and the check outweighed the forward 5:1 on an
# H200 (2026-11-06). Its own budget: 4 GiB = 540 rows, well under a 27B audit's forward peak.
# A miss whose Gumbel score gap is over this (``n_far_miss``): far from any near-tie. Honest misses stay under
# it (Qwen3.8-27B at T 1: q99.9 0.64, max 2.9, 2026-10-31); a token written in place of the draw is usually past it.
FAR_MISS_GAP = 4.0
_FAR_MISS = -math.expm1(-FAR_MISS_GAP)
_WARP_WORKSPACE_BYTES = int(os.environ.get("RELIQUARY_DRAW_WARP_WORKSPACE_MIB", "4096")) * 1024 * 1024


@dataclass(frozen=True)
class SeedConsistencyDiagnostics:
    n_positions: int = 0
    n_stochastic: int = 0
    n_exact_match: int = 0
    n_boundary_match: int = 0
    n_hard_mismatch: int = 0
    n_deterministic_hard_mismatch: int = 0
    n_miss_gt_0_01: int = 0
    n_miss_gt_0_05: int = 0
    n_miss_gt_0_10: int = 0
    max_cdf_miss: float = 0.0
    first_hard_mismatch_offset: int | None = None
    n_drawn_exact_match: int = 0      # exact picks over every position (``n_exact_match``: stochastic ones only)
    last_miss: float = 0.0            # the last position's miss (0 when exact): an end the pick did not make
    n_far_miss: int = 0               # positions whose gap is over FAR_MISS_GAP (the last one included)


def warp(logits: torch.Tensor, t: float, top_k: int, top_p: float) -> torch.Tensor:
    """Temperature -> top-k -> top-p, returned in canonical (token-id ascending) order."""
    lg = logits.float() / float(t)
    if top_k and top_k > 0:
        k = min(top_k, lg.numel())
        kth = torch.topk(lg, k).values[-1]
        lg = torch.where(lg < kth, torch.full_like(lg, float("-inf")), lg)
    probs = torch.softmax(lg, dim=-1)
    if top_p and top_p < 1.0:
        sp, si = torch.sort(probs, descending=True)
        cum = torch.cumsum(sp, dim=-1)
        sp = torch.where((cum - sp) < top_p, sp, torch.zeros_like(sp))  # include crossing token
        probs = torch.zeros_like(probs).scatter(-1, si, sp)
    return probs / probs.sum()


@dataclass(frozen=True, slots=True)
class Warp:
    """What a Gumbel draw samples: softmax(logits / t) over ``warp_support``. The default is the
    identity warp (T=1, full vocabulary). ``top_k`` 0 and ``top_p`` 1 and ``min_p`` 0 are off."""

    t: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    min_p: float = 0.0

    @property
    def identity(self) -> bool:
        return self.t == 1.0 and self.top_k <= 0 and self.top_p >= 1.0 and self.min_p <= 0.0

    def to_dict(self) -> dict:
        return {"t": self.t, "top_k": self.top_k, "top_p": self.top_p, "min_p": self.min_p}

    @classmethod
    def from_dict(cls, raw: Mapping) -> "Warp":
        if not isinstance(raw, Mapping) or set(raw) != {"t", "top_k", "top_p", "min_p"}:
            raise ValueError(f"a warp has exactly t, top_k, top_p and min_p, got {raw!r}")
        if isinstance(raw["top_k"], bool) or not isinstance(raw["top_k"], int):
            raise ValueError(f"warp top_k must be a whole number, got {raw['top_k']!r}")
        warp = cls(t=float(raw["t"]), top_k=int(raw["top_k"]), top_p=float(raw["top_p"]),
                   min_p=float(raw["min_p"]))
        check_warp(warp)
        return warp

    def widened(self, margin: float) -> "Warp":
        """Every cut moved by ``margin`` (> 0 looser, < 0 tighter): top_k by a ``|margin|`` share of k (at least
        one token), top_p by ``margin``, min_p by a ``margin`` share of itself. The validator's tolerance for a
        cut that moved under drift (``seed_consistency_diagnostics``)."""
        if margin == 0:
            return self
        top_k = self.top_k
        if top_k > 0:
            step = max(1, math.ceil(abs(margin) * top_k))
            top_k = top_k + step if margin > 0 else max(1, top_k - step)
        top_p = self.top_p if self.top_p >= 1.0 else min(1.0, max(0.0, self.top_p + margin))
        return Warp(t=self.t, top_k=top_k, top_p=top_p, min_p=self.min_p * (1.0 - margin))


IDENTITY_WARP = Warp()


def check_warp(warp: Warp) -> None:
    if not (math.isfinite(warp.t) and warp.t > 0):
        raise ValueError(f"warp temperature must be finite and positive, got {warp.t}")
    if warp.top_k < 0:
        raise ValueError(f"warp top_k must be 0 (off) or positive, got {warp.top_k}")
    if not 0.0 < warp.top_p <= 1.0:
        raise ValueError(f"warp top_p must be in (0, 1], got {warp.top_p}")
    if not 0.0 <= warp.min_p < 1.0:
        raise ValueError(f"warp min_p must be in [0, 1), got {warp.min_p}")


def warp_support(x: torch.Tensor, warp: Warp) -> torch.Tensor:
    """[n, V] bool: the tokens ``warp`` keeps of the temperature-scaled logits ``x`` [n, V]. Top-k keeps the k
    highest; top-p then keeps, in descending order over the top-k set renormalised, each token whose mass before
    it is under top_p (the crossing token kept); min-p keeps tokens at least min_p times the most likely one.
    The most likely token always stays."""
    keep = torch.ones_like(x, dtype=torch.bool)
    vocab = int(x.shape[-1])
    k = warp.top_k if 0 < warp.top_k < vocab else vocab
    if k < vocab or warp.top_p < 1.0:
        values, index = torch.topk(x.float(), k, dim=-1)
        ranked = torch.ones_like(values, dtype=torch.bool)
        if warp.top_p < 1.0:
            probs = torch.softmax(values, dim=-1)
            ranked = (torch.cumsum(probs, dim=-1) - probs) < warp.top_p
            ranked[:, 0] = True
        keep = torch.zeros_like(keep).scatter(-1, index, ranked)
    if warp.min_p > 0.0:
        xf = x.float()
        top = xf.max(dim=-1, keepdim=True).values
        # ``| (xf == top)``: a min_p over 1 (a tightened cut, ``Warp.widened``) still keeps the most likely token.
        keep &= (xf >= top + math.log(warp.min_p)) | (xf == top)
    return keep


def warped_logits(logits: torch.Tensor, warp: Warp) -> torch.Tensor:
    """``logits / t`` in float32, -inf outside ``warp_support``: the scores the Gumbel draw adds its noise to.
    The identity warp returns ``logits`` itself (the RL draw, bit for bit)."""
    if warp.identity:
        return logits
    x = logits.float() / float(warp.t) if warp.t != 1.0 else logits.float()
    if warp.top_k <= 0 and warp.top_p >= 1.0 and warp.min_p <= 0.0:
        return x
    return x.masked_fill(~warp_support(x, warp), float("-inf"))


def pick(probs: torch.Tensor, u: float) -> int:
    """First token id whose cumulative probability exceeds u (inverse-CDF)."""
    cdf = torch.cumsum(probs, dim=-1)
    u_tensor = torch.tensor(float(u), device=cdf.device, dtype=cdf.dtype)
    idx = int(torch.searchsorted(cdf, u_tensor, right=True))
    return min(idx, probs.numel() - 1)


def _lp(b: bytes) -> bytes:
    return len(b).to_bytes(2, "big") + b


def u_at(randomness: str, prompt_idx: int, checkpoint_hash: str,
         rollout_index: int, t: int, *, domain: str | None = None) -> float:
    """Public uniform in [0, 1) for rollout `rollout_index`, completion position `t`.

    v2: the hotkey is deliberately NOT hashed. The forced group for a prompt is
    therefore identical for every miner in the window, so one operator's N hotkeys
    yield N copies of the same draw — variance farming (best-of-N distinct draws)
    is impossible. Anti-pregeneration still holds: `randomness` is unknown until
    the window opens. Keyed on the v2 domain so v1 and v2 streams never collide.
    ``domain``: another stream's own domain (the eval draw's), else the protocol's.
    """
    msg = ((domain or FORCED_SEED_DOMAIN).encode()
           + _lp(randomness.encode())
           + int(prompt_idx).to_bytes(8, "big")
           + _lp(checkpoint_hash.encode())
           + int(rollout_index).to_bytes(4, "big")
           + int(t).to_bytes(4, "big"))
    return int.from_bytes(hashlib.sha256(msg).digest()[:8], "big") / 2.0**64


def u_range(randomness: str, prompt_idx: int, checkpoint_hash: str, rollout_index: int, n: int, *,
            domain: str | None = None) -> list[float]:
    """``[u_at(randomness, prompt_idx, checkpoint_hash, rollout_index, t) for t in range(n)]``, bit for bit: every
    message shares its prefix up to ``t``, so the prefix is hashed once and each position only adds its 4 bytes
    (~2.5x faster than ``u_at``; the trainer draws ~190M of them per step)."""
    prefix = hashlib.sha256((domain or FORCED_SEED_DOMAIN).encode()
                            + _lp(randomness.encode())
                            + int(prompt_idx).to_bytes(8, "big")
                            + _lp(checkpoint_hash.encode())
                            + int(rollout_index).to_bytes(4, "big"))
    copy, from_bytes, scale = prefix.copy, int.from_bytes, 2.0**64
    out = []
    append = out.append
    for t in range(int(n)):
        h = copy()
        h.update(t.to_bytes(4, "big"))
        append(from_bytes(h.digest()[:8], "big") / scale)
    return out


DRAW_INVERSE_CDF = "inverse_cdf"
DRAW_GUMBEL_MAX = "gumbel_max"
DRAWS = (DRAW_INVERSE_CDF, DRAW_GUMBEL_MAX)


def check_draw(draw: str, *, t: float = 1.0, top_k: int = 0, top_p: float = 1.0, min_p: float = 0.0) -> None:
    """Refuse an unknown draw, a malformed warp, and min-p under the inverse CDF (its warp has none)."""
    if draw not in DRAWS:
        raise ValueError(f"unknown forced draw {draw!r}; expected one of {DRAWS}")
    check_warp(_warp_of(t, top_k, top_p, min_p))
    if draw == DRAW_INVERSE_CDF and min_p:
        raise ValueError(f"the inverse_cdf draw has no min_p, got {min_p}")


def _warp_of(t, top_k, top_p, min_p) -> Warp:
    # top_k -1 is verl's "off", as 0.
    return Warp(t=float(t), top_k=max(0, int(top_k or 0)), top_p=1.0 if top_p is None else float(top_p),
                min_p=float(min_p or 0.0))


def gumbel_key(u: float) -> int:
    """The int64 key of a position's Gumbel noise: the public uniform's 64-bit image."""
    unsigned = int(float(u) * 2.0**64) & _MASK64
    return unsigned - (1 << 64) if unsigned >= 1 << 63 else unsigned


_MASK64 = (1 << 64) - 1
# splitmix64 constants as int64 (torch has no uint64 arithmetic); products wrap mod 2**64.
_GOLDEN = 0x9E3779B97F4A7C15 - (1 << 64)
_MIX1 = 0xBF58476D1CE4E5B9 - (1 << 64)
_MIX2 = 0x94D049BB133111EB - (1 << 64)


def _lsr(x: torch.Tensor, shift: int) -> torch.Tensor:
    """Logical right shift of int64 (torch's >> is arithmetic)."""
    return (x >> shift) & ((1 << (64 - shift)) - 1)


def _splitmix_bits(keys: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """The 53-bit integer of U (module doc) for broadcast int64 ``keys`` and ``ids``."""
    x = keys.to(torch.int64) * _GOLDEN + ids.to(torch.int64) * _MIX1
    x = (x ^ _lsr(x, 30)) * _MIX1
    x = (x ^ _lsr(x, 27)) * _MIX2
    x = x ^ _lsr(x, 31)
    return _lsr(x, 11)


def gumbel_uniform_bits(keys: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """[n] keys x [V] token ids -> [n, V] int64 holding the 53-bit integer of U (see module doc)."""
    return _splitmix_bits(keys.to(torch.int64)[:, None], ids.to(torch.int64)[None, :])


# musl/fdlibm logf, every constant exactly a float32; see ``_logf``.
LOGF_LN2_HI = 0.6931381225585938          # 0x3f317180
LOGF_LN2_LO = 9.05800061445916e-06        # 0x3717f7d1
LOGF_LG1 = 0.6666666269302368             # 0xaaaaaa * 2**-24
LOGF_LG2 = 0.40000972151756287            # 0xccce13 * 2**-25
LOGF_LG3 = 0.2849878668785095             # 0x91e9ee * 2**-25
LOGF_LG4 = 0.24279078841209412            # 0xf89e26 * 2**-26
LOGF_SQRT_HALF_BITS = 0x3F3504F3          # float32 sqrt(0.5)
LIMB_BITS = 18                            # the 54-bit integer -> float32 split


def _logf(x: torch.Tensor) -> torch.Tensor:
    """Natural log of a positive normal float32 tensor from IEEE +, -, *, / alone (musl logf,
    < 1 ulp), so every device that rounds each operation to nearest gets the same bits:
    x = 2**k * r with r in [sqrt(1/2), sqrt(2)), f = r - 1, s = f / (2 + f) and
    log x = (((s * (hfsq + R) + k * LN2_LO) - hfsq) + f) + k * LN2_HI, hfsq = (0.5 * f) * f,
    R = z * (LG1 + w * LG3) + w * (LG2 + w * LG4), z = s * s, w = z * z (no fused multiply-add)."""
    ix = x.view(torch.int32) + (0x3F800000 - LOGF_SQRT_HALF_BITS)
    k = ((ix >> 23) - 0x7F).float()
    f = ((ix & 0x007FFFFF) + LOGF_SQRT_HALF_BITS).view(torch.float32) - 1.0
    s = f / (f + 2.0)
    z = s * s
    w = z * z
    big_r = z * (w * LOGF_LG3 + LOGF_LG1) + w * (w * LOGF_LG4 + LOGF_LG2)
    hfsq = (f * 0.5) * f
    return (((s * (hfsq + big_r) + k * LOGF_LN2_LO) - hfsq) + f) + k * LOGF_LN2_HI


def gumbel_noise_from_bits(bits: torch.Tensor) -> torch.Tensor:
    """float32 standard Gumbel noise of the 53-bit integers ``bits`` (the module doc's U,
    computed as the module doc's float32 recipe): the CPU oracle of ``gumbel_kernel``."""
    m = bits.to(torch.int64)
    low = m < (1 << 52)
    q = torch.where(low, 2 * m + 1, (1 << 54) - 2 * m - 1)
    mask = (1 << LIMB_BITS) - 1
    hi = (q >> (2 * LIMB_BITS)).float() * float(1 << (2 * LIMB_BITS))
    mid = ((q >> LIMB_BITS) & mask).float() * float(1 << LIMB_BITS)
    t = ((hi + mid) + (q & mask).float()) * 2.0**-54
    x = torch.where(low, t, 1.0 - t)
    c = torch.where(low, torch.zeros_like(t), (-t) - (x - 1.0))
    e = -(_logf(x) + c / x)
    return -_logf(e)


def gumbel_noise(keys: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """[n, V] float32 standard Gumbel noise for positions ``keys`` and tokens ``ids``."""
    return gumbel_noise_from_bits(gumbel_uniform_bits(keys, ids))


# int64/float32 [rows, vocab] temporaries of the torch noise (~8 bytes x 6 live at once).
_GUMBEL_WORKSPACE_BYTES = 256 * 1024 * 1024


def _gumbel_chunk_rows(vocab: int) -> int:
    return max(1, _GUMBEL_WORKSPACE_BYTES // (max(1, vocab) * 8 * 6))


def host_to_device(values: list, dtype: torch.dtype, device) -> torch.Tensor:
    """``torch.tensor(values, device=device)`` without blocking the host on the stream: a pageable host-to-CUDA
    copy waits for every kernel already queued, which in vLLM's sampler stalls async scheduling each decode
    step (measured on an RTX 4090, 9B: the forced draw cost 15 % of decode throughput through this wait)."""
    cpu = torch.tensor(values, dtype=dtype)
    if torch.device(device).type != "cuda":
        return cpu.to(device)
    return cpu.pin_memory().to(device, non_blocking=True)


def _gumbel_keys(draws: list[float], device) -> torch.Tensor:
    return host_to_device([gumbel_key(u) for u in draws], torch.int64, device)


def _gumbel_scores(logits: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
    """logit + G in float32 for a chunk of rows, on the logits' device (torch reference)."""
    ids = torch.arange(logits.shape[-1], dtype=torch.int64, device=logits.device)
    return logits.float() + gumbel_noise(keys, ids)


_TRITON_ARGMAX = None


def _triton_argmax():
    global _TRITON_ARGMAX
    if _TRITON_ARGMAX is None:
        try:
            from reliquary.environment.gumbel_kernel import gumbel_argmax_triton
        except Exception:  # no triton: the torch reference is the same function
            gumbel_argmax_triton = False
        _TRITON_ARGMAX = gumbel_argmax_triton
    return _TRITON_ARGMAX


def gumbel_argmax_reference(logits: torch.Tensor, keys: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(argmax_v (logit + G) as int64 [n], its float32 score [n]) in chunked torch ops; the first
    index wins a tie, like ``torch.argmax`` and the kernel."""
    n = int(logits.shape[0])
    picks = torch.empty(n, dtype=torch.int64, device=logits.device)
    best = torch.empty(n, dtype=torch.float32, device=logits.device)
    step = _gumbel_chunk_rows(int(logits.shape[-1]))
    for start in range(0, n, step):
        end = min(n, start + step)
        scores = _gumbel_scores(logits[start:end], keys[start:end])
        best[start:end] = scores.max(dim=-1).values
        picks[start:end] = scores.argmax(dim=-1)
    return picks, best


def gumbel_argmax(logits: torch.Tensor, keys: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``gumbel_argmax_reference``, fused in one Triton pass on CUDA when triton imports (no
    [n, V] temporary; bit-identical scores, so identical picks)."""
    if logits.is_cuda and int(logits.shape[0]) > 0:
        kernel = _triton_argmax()
        if kernel:
            return kernel(logits, keys)
    return gumbel_argmax_reference(logits, keys)


def gumbel_gaps(logits: torch.Tensor, draws: list[float], tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The Gumbel picks of ``logits`` [n, vocab] and, per row, how far ``tokens`` [n] is from being the pick: the best
    score minus the token's score (``s = logit + G``), 0 where the token is the pick."""
    keys = _gumbel_keys(draws, logits.device)
    picks, best = gumbel_argmax(logits, keys)
    tokens = tokens.to(logits.device)
    own = logits.float().gather(1, tokens[:, None])[:, 0] + gumbel_noise_from_bits(_splitmix_bits(keys, tokens))
    return picks, torch.where(picks == tokens, torch.zeros_like(best), (best - own).clamp_min(0.0))


def pick_rows(logits: torch.Tensor, draws: list[float], *, draw: str = DRAW_INVERSE_CDF,
              t: float = 1.0, top_k: int = 0, top_p: float = 1.0, min_p: float = 0.0) -> torch.Tensor:
    """The forced pick of each row of ``logits`` [n, vocab] for its public uniform ``draws[i]``,
    as a [n] int64 tensor on the logits' device. The one batched pick the miner's processors
    and the validator's checks share."""
    check_draw(draw, t=t, top_k=top_k, top_p=top_p, min_p=min_p)
    if len(draws) != int(logits.shape[0]):
        raise ValueError("one public uniform per logits row is required")
    if draw == DRAW_GUMBEL_MAX:
        scores = warped_logits(logits, _warp_of(t, top_k, top_p, min_p))
        return gumbel_argmax(scores, _gumbel_keys(draws, logits.device))[0]
    probs = _warp_batch(logits, t=t, top_k=top_k, top_p=top_p)
    cdf = torch.cumsum(probs, dim=-1)
    uniforms = torch.tensor(draws, device=cdf.device, dtype=cdf.dtype).unsqueeze(1)
    picks = torch.searchsorted(cdf, uniforms, right=True).squeeze(1)
    return picks.clamp(max=probs.shape[-1] - 1)


def forced_pick_diagnostics(logits: torch.Tensor, token_id: int, u: float, *,
                            draw: str = DRAW_INVERSE_CDF, t: float = 1.0, top_k: int = 0,
                            top_p: float = 1.0) -> tuple[bool, float]:
    """One position: is ``token_id`` the forced pick, and how far is it from being it.

    inverse_cdf: the distance from ``u`` to the token's CDF interval. gumbel_max: the
    relative score shortfall ``1 - exp(-(s_win - s_token))`` with ``s = logit + G``, in
    [0, 1), 0 for the pick (telemetry, like the CDF distance)."""
    check_draw(draw, t=t, top_k=top_k, top_p=top_p)
    token = int(token_id)
    if draw == DRAW_GUMBEL_MAX:
        scores = _gumbel_scores(logits.reshape(1, -1), _gumbel_keys([u], logits.device))[0]
        if int(scores.argmax()) == token:
            return True, 0.0
        return False, float(-torch.expm1(-(scores.max() - scores[token])).item())
    probs = warp(logits.float(), t=t, top_k=top_k, top_p=top_p)
    if pick(probs, u) == token:
        return True, 0.0
    cdf = torch.cumsum(probs, dim=-1)
    upper = float(cdf[token].item())
    lower = upper - float(probs[token].item())
    u_value = float(torch.tensor(float(u), device=probs.device, dtype=probs.dtype).item())
    if u_value < lower:
        miss = lower - u_value
    elif u_value >= upper:
        miss = u_value - upper
    else:
        miss = 0.0
    return False, max(0.0, float(miss))


def _warp_batch(logits: torch.Tensor, t: float, top_k: int, top_p: float) -> torch.Tensor:
    """Row-batched ``warp``: logits [n, vocab] -> probs [n, vocab], bit-identical
    per row to the 1-D ``warp`` (each op is independent along dim=-1) but with no
    per-row Python loop."""
    lg = logits.float() / float(t)
    if top_k and top_k > 0:
        k = min(top_k, lg.shape[-1])
        kth = torch.topk(lg, k, dim=-1).values[..., -1:]
        lg = torch.where(lg < kth, torch.full_like(lg, float("-inf")), lg)
    probs = torch.softmax(lg, dim=-1)
    if top_p and top_p < 1.0:
        sp, si = torch.sort(probs, descending=True, dim=-1)
        cum = torch.cumsum(sp, dim=-1)
        sp = torch.where((cum - sp) < top_p, sp, torch.zeros_like(sp))
        probs = torch.zeros_like(probs).scatter(-1, si, sp)
    return probs / probs.sum(dim=-1, keepdim=True)


def _interval_stats_dense(
    chunk_logits: torch.Tensor,
    toks: torch.Tensor,
    *,
    t: float,
    top_k: int,
    top_p: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference path: full-vocab warp + CDF. Returns (max_prob, lower, upper, mass)."""
    probs = _warp_batch(chunk_logits, t=t, top_k=top_k, top_p=top_p)
    cdf = torch.cumsum(probs, dim=-1)
    row = torch.arange(chunk_logits.shape[0], device=cdf.device)
    upper = cdf[row, toks]
    mass = probs[row, toks]
    return probs.max(dim=-1).values, upper - mass, upper, mass


# Extra topk slots beyond top_k so boundary ties at the kth value stay inside
# the window. Rows whose ties might extend past the window fall back to the
# dense path, so the sparse result is never a guess.
_SPARSE_TIE_MARGIN = 32


def _interval_stats_sparse(
    chunk_logits: torch.Tensor,
    toks: torch.Tensor,
    *,
    t: float,
    top_k: int,
    top_p: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Same math as ``_interval_stats_dense`` restricted to the top-k window.

    Only ≤ ``top_k`` tokens (plus kth-value ties) survive the warp, so the
    per-position CDF interval needs a ~52-value window, not a 248k-vocab sort
    and cumsum. Candidate selection runs on the raw logits (bf16→fp32 and /t
    are monotone, so the survivor set is identical); all arithmetic then runs
    in fp32 on the gathered window, mirroring the dense path. Rows whose kth
    value still ties at the window edge are recomputed densely by the caller.
    """
    vocab = int(chunk_logits.shape[-1])
    window = min(vocab, max(1, int(top_k)) + _SPARSE_TIE_MARGIN)
    vals, idx = torch.topk(chunk_logits, window, dim=-1)
    lg = vals.float() / float(t)
    if top_k and top_k > 0 and top_k < vocab:
        kth = lg[:, min(top_k, window) - 1 : min(top_k, window)]
        tie_overflow = lg[:, -1:] >= kth
        lg = torch.where(lg < kth, torch.full_like(lg, float("-inf")), lg)
    else:
        tie_overflow = torch.zeros_like(lg[:, -1:], dtype=torch.bool)
    probs = torch.softmax(lg, dim=-1)
    if top_p and top_p < 1.0:
        # vals are already sorted descending, so probs are too — the top-p
        # walk needs no extra sort.
        cum = torch.cumsum(probs, dim=-1)
        probs = torch.where(
            (cum - probs) < top_p, probs, torch.zeros_like(probs)
        )
    probs = probs / probs.sum(dim=-1, keepdim=True)
    tok_col = toks.unsqueeze(1)
    mass = (probs * (idx == tok_col)).sum(dim=-1)
    upper = (probs * (idx <= tok_col)).sum(dim=-1)
    max_probs = probs.max(dim=-1).values
    # Poison overflow rows so the caller can spot and recompute them densely.
    overflow = tie_overflow.squeeze(1)
    nan = torch.full_like(mass, float("nan"))
    return (
        torch.where(overflow, nan, max_probs),
        torch.where(overflow, nan, upper - mass),
        torch.where(overflow, nan, upper),
        torch.where(overflow, nan, mass),
    )


def seed_consistency_diagnostics(
    logits: torch.Tensor,
    token_ids: list[int],
    u_values: list[float],
    *,
    t: float,
    top_k: int,
    top_p: float,
    stochastic_threshold: float,
    boundary_epsilon: float,
    position_offsets: list[int] | None = None,
    logit_positions: list[int] | None = None,
    draw: str = DRAW_INVERSE_CDF,
    min_p: float = 0.0,
    edge_margin: float = 0.0,
    far_out: list | None = None,
    far_threshold: float = 0.0,
) -> SeedConsistencyDiagnostics:
    """Classify exact picks and numerical CDF-boundary misses on GPU.

    A submitted token is exact when the public uniform lies in its
    validator-recomputed inverse-CDF interval. A non-exact token is only
    boundary-compatible when the uniform is within ``boundary_epsilon`` of
    that interval. This distinguishes numerical drift near a real decision
    boundary from generic percentage forgiveness for arbitrary branch edits.

    Under ``gumbel_max`` a token is exact when it is ``argmax(logit + G)``, and
    its miss is the relative score shortfall ``1 - exp(-(s_win - s_token))``
    (``forced_pick_diagnostics``), classified against ``boundary_epsilon`` in
    those units; the ``max_cdf_miss`` and ``n_miss_gt_*`` fields then carry it.
    A position is stochastic by the same max-probability rule for both draws.

    Under a warped Gumbel draw (``Warp``) the pick is over the validator's support, and a miss is
    scored against a support tightened by ``edge_margin`` (``Warp.widened``): a boundary token the
    miner's cut dropped never makes a gap. A token outside the support widened by ``edge_margin`` is
    impossible (miss 1); inside it, its miss is the score gap to the tight support's best, so a
    token the miner's cut kept where the validator's did not is an ordinary near-tie miss. A warp that keeps one
    token (top_k 1: greedy) scores its misses on the raw logits alone, whatever their rank (``_greedy``).

    ``far_out``, when given, receives one ``({offset: miss}, largest other miss)``: every position whose miss is
    over ``far_threshold``, keyed by its offset (its index among ``logit_positions`` when those are given), and the
    largest miss of the rest. Nothing is appended for an empty row.
    """
    check_draw(draw, t=t, top_k=top_k, top_p=top_p, min_p=min_p)
    warp = _warp_of(t, top_k, top_p, min_p)
    warped = draw == DRAW_GUMBEL_MAX and not warp.identity
    available_rows = (
        len(logit_positions)
        if logit_positions is not None
        else int(logits.shape[0])
    )
    n = min(len(token_ids), len(u_values), available_rows)
    if position_offsets is not None:
        n = min(n, len(position_offsets))
    if n == 0:
        return SeedConsistencyDiagnostics()
    if boundary_epsilon < 0:
        raise ValueError("boundary_epsilon must be non-negative")
    selected_positions = None
    if logit_positions is not None:
        selected_positions = [int(value) for value in logit_positions[:n]]
        row_count = int(logits.shape[0])
        if any(value < 0 or value >= row_count for value in selected_positions):
            raise ValueError("logit_positions contains an out-of-range row")

    vocab_size = max(1, int(logits.shape[-1]))
    # Full-support sampling (v4: top_k=0; verl uses -1) has no top-k window to
    # restrict to: the sparse path would renormalise a 33-token slice and its
    # tie-overflow fallback is unreachable at top_k<=0, so honest full-support
    # picks would be misclassified. Route straight to the dense intervals.
    full_support = not (top_k and 0 < int(top_k) < vocab_size)
    chunk_rows = max(
        1,
        min(n, _DIAGNOSTIC_FLOAT_WORKSPACE_BYTES // (vocab_size * 4)),
    )
    if warped and _warp_slice_width(_warp_of(t, top_k, top_p, min_p), edge_margin, vocab_size):
        # The slice path holds the projected rows and one top-k: bigger chunks, far fewer launches.
        chunk_rows = max(1, min(n, _WARP_WORKSPACE_BYTES // (vocab_size * 4 * 2)))
    elif warped:
        # Support masks, a top-k sort and three masked score copies per row.
        chunk_rows = max(1, min(n, _WARP_WORKSPACE_BYTES // (vocab_size * 4 * 8)))
    elif draw == DRAW_GUMBEL_MAX and not (str(logits.device).startswith("cuda") and _triton_argmax()):
        # The torch reference holds ~6 float64 [rows, V] temporaries; the fused kernel none (an RL audit of 120k
        # positions at the reference's 21 rows a chunk spent ~70 s in 5,700 chunks, 2026-10-18).
        chunk_rows = min(chunk_rows, _gumbel_chunk_rows(vocab_size))
    # Accumulated on the device, read once: a host sync per chunk dominated long rollouts.
    counts = None
    max_cdf_miss = None
    first_hard = None
    last_miss = None
    for start in range(0, n, chunk_rows):
        end = min(n, start + chunk_rows)
        if selected_positions is None:
            chunk_logits = logits[start:end]
        else:
            row_indices = torch.tensor(
                selected_positions[start:end],
                device=logits.device,
                dtype=torch.long,
            )
            chunk_logits = logits.index_select(0, row_indices)

        toks = torch.tensor(
            [int(x) for x in token_ids[start:end]],
            device=chunk_logits.device,
            dtype=torch.long,
        )
        if warped:
            exact, miss, stochastic = _gumbel_warp_chunk_stats(
                chunk_logits, toks, [float(x) for x in u_values[start:end]], warp,
                float(edge_margin), stochastic_threshold,
            )
        elif draw == DRAW_GUMBEL_MAX:
            exact, miss, stochastic = _gumbel_chunk_stats(
                chunk_logits, toks, [float(x) for x in u_values[start:end]],
                stochastic_threshold,
            )
        else:
            exact, miss, stochastic = _cdf_chunk_stats(
                chunk_logits, toks, [float(x) for x in u_values[start:end]],
                t=t, top_k=top_k, top_p=top_p, full_support=full_support,
                stochastic_threshold=stochastic_threshold,
            )
        boundary_match = exact | (miss <= float(boundary_epsilon))
        hard_mismatch = ~boundary_match
        deterministic_hard = hard_mismatch & ~stochastic
        offsets = torch.tensor(
            (
                [int(value) for value in position_offsets[start:end]]
                if position_offsets is not None
                else list(range(start, end))
            ),
            device=miss.device,
            dtype=torch.long,
        )
        hard_offsets = offsets[hard_mismatch]
        if far_out is not None:
            # The positions past ``far_threshold`` and their misses, and the largest miss of the others: kept on the
            # device, read once below.
            above = miss > float(far_threshold)
            far_out.append((offsets[above], miss[above],
                            torch.where(above, torch.zeros_like(miss), miss).max()))

        chunk_counts = torch.stack(
            (
                stochastic.sum(),
                (stochastic & exact).sum(),
                boundary_match.sum(),
                hard_mismatch.sum(),
                deterministic_hard.sum(),
                (miss > 0.01).sum(),
                (miss > 0.05).sum(),
                (miss > 0.10).sum(),
                exact.sum(),
                (miss > _FAR_MISS).sum(),
            )
        )
        chunk_max = miss.max().double()
        last_miss = miss[-1]
        chunk_first = (hard_offsets.min() if hard_offsets.numel()
                       else torch.tensor(-1, device=offsets.device, dtype=torch.long))
        if counts is None:
            counts, max_cdf_miss, first_hard = chunk_counts, chunk_max, chunk_first
        else:
            counts = counts + chunk_counts
            max_cdf_miss = torch.maximum(max_cdf_miss, chunk_max)
            first_hard = torch.where((first_hard < 0) | ((chunk_first >= 0) & (chunk_first < first_hard)),
                                     chunk_first, first_hard)

    counts = [int(value) for value in counts.tolist()]
    if far_out is not None:
        found = [(o.tolist(), m.tolist(), float(r)) for o, m, r in far_out]
        far_out.clear()
        far_out.append(({int(p): float(x) for offs, ms, _ in found for p, x in zip(offs, ms)},
                        max((r for _, _, r in found), default=0.0)))
    max_cdf_miss = float(max_cdf_miss.item())
    first_hard = int(first_hard.item())
    last_miss = float(last_miss.item())
    first_hard_mismatch_offset = None if first_hard < 0 else first_hard
    return SeedConsistencyDiagnostics(
        n_positions=n,
        n_stochastic=int(counts[0]),
        n_exact_match=int(counts[1]),
        n_boundary_match=int(counts[2]),
        n_hard_mismatch=int(counts[3]),
        n_deterministic_hard_mismatch=int(counts[4]),
        n_miss_gt_0_01=int(counts[5]),
        n_miss_gt_0_05=int(counts[6]),
        n_miss_gt_0_10=int(counts[7]),
        max_cdf_miss=max_cdf_miss,
        first_hard_mismatch_offset=first_hard_mismatch_offset,
        n_drawn_exact_match=int(counts[8]),
        last_miss=last_miss,
        n_far_miss=int(counts[9]),
    )


def _gumbel_chunk_stats(chunk_logits, toks, draws, stochastic_threshold):
    """(exact, miss, stochastic) per row under the Gumbel draw."""
    max_probs = torch.softmax(chunk_logits.float(), dim=-1).max(dim=-1).values
    keys = _gumbel_keys(draws, chunk_logits.device)
    picks, best = gumbel_argmax(chunk_logits, keys)
    token_scores = (chunk_logits.gather(1, toks.unsqueeze(1)).squeeze(1).float()
                    + gumbel_noise_from_bits(_splitmix_bits(keys, toks)))
    exact = picks == toks
    miss = torch.where(exact, torch.zeros_like(best), -torch.expm1(-(best - token_scores)))
    return exact, miss, max_probs < stochastic_threshold


def _warp_slice_width(warp: Warp, edge_margin: float, vocab: int) -> int:
    """How many top tokens hold every support the warped check reads (exact, tight, loose), or 0 when no top-k
    bounds them and the check must read the whole vocabulary."""
    k = max(warp.top_k, warp.widened(edge_margin).top_k) if edge_margin else warp.top_k
    return k if 0 < warp.top_k and k < vocab else 0


def _greedy(warp: Warp) -> bool:
    """A warp that keeps one token (top_k 1): greedy decoding, whatever the noise. Its misses are scored on the
    logits alone: with the noise, an honest flip between two near-tied logits would carry the difference of two
    independent Gumbel draws (logistic, over the 4.0 tolerance about 2 % of the time) and read as an edit. The
    gap is in raw logits, never divided by the temperature: the temperature does not move a greedy pick, and a
    high one would shrink every gap (a job refuses top_k 1 at any temperature but 1, ``corpus.job``). Any token is
    possible, its gap to the top logit the only measure: a widened top 1 keeps two tokens, and an honest pick third
    in a three-way near-tie read as impossible (2026-11-14, SciCode: max_gap null on three of three attempts)."""
    return warp.top_k == 1


def _first_max(scores: torch.Tensor) -> torch.Tensor:
    best = scores.max(dim=-1, keepdim=True).values
    ids = torch.arange(scores.shape[-1], device=scores.device).expand_as(scores)
    return torch.where(scores == best, ids, scores.shape[-1]).min(dim=-1).values


def _gumbel_warp_chunk_stats(chunk_logits, toks, draws, warp, edge_margin, stochastic_threshold):
    """(exact, miss, stochastic) per row under a warped Gumbel draw (``seed_consistency_diagnostics``).

    With a top-k cut every support lies in the row's top ``_warp_slice_width`` tokens, so the noise, the
    supports and the picks are computed on that slice alone: one top-k over the vocabulary instead of three
    top-k, two noise passes and the masked copies. Same scores bit for bit; the lowest token id still wins a
    tie, as in ``gumbel_argmax``."""
    width = _warp_slice_width(warp, edge_margin, int(chunk_logits.shape[-1]))
    if not width:
        return _gumbel_warp_chunk_stats_dense(chunk_logits, toks, draws, warp, edge_margin, stochastic_threshold)
    logits = chunk_logits.float()
    values, index = torch.topk(logits, width, dim=-1)
    x = values / float(warp.t)
    keys = _gumbel_keys(draws, x.device)
    greedy = _greedy(warp)
    scores = values if greedy else x + gumbel_noise_from_bits(_splitmix_bits(keys[:, None], index))
    support = warp_support(x, warp)
    tight = warp_support(x, warp.widened(-edge_margin)) & support
    loose = warp_support(x, warp.widened(edge_margin)) | support
    no_id = torch.iinfo(torch.int64).max

    def pick(mask):
        masked = scores.masked_fill(~mask, float("-inf"))
        best = masked.max(dim=-1).values
        return torch.where(masked == best[:, None], index, no_id).min(dim=-1).values, best

    picks, _ = pick(support)
    _, best = pick(tight)
    own = logits.gather(1, toks.unsqueeze(1)).squeeze(1)
    if not greedy:
        own = own / float(warp.t) + gumbel_noise_from_bits(_splitmix_bits(keys, toks))
    exact = picks == toks
    near = -torch.expm1(-(best - own).clamp_min(0.0))
    possible = torch.ones_like(exact) if greedy else ((index == toks[:, None]) & loose).any(dim=-1)
    miss = torch.where(exact, torch.zeros_like(near), torch.where(possible, near, torch.ones_like(near)))
    max_probs = torch.softmax(x.masked_fill(~support, float("-inf")), dim=-1).max(dim=-1).values
    return exact, miss, max_probs < stochastic_threshold


def _warp_supports(x, warps):
    """``warp_support`` for several warps over the same ``x``: when none has a top-k cut, one ranking of the whole
    vocabulary serves every top-p threshold (the same top-k, softmax and cumsum ``warp_support`` computes, so the
    same masks bit for bit) instead of one full-vocabulary top-k per warp."""
    vocab = int(x.shape[-1])
    if any(0 < w.top_k < vocab for w in warps):
        return [warp_support(x, w) for w in warps]
    ranked_by = [w for w in warps if w.top_p < 1.0]
    out = []
    if ranked_by:
        values, index = torch.topk(x.float(), vocab, dim=-1)
        probs = torch.softmax(values, dim=-1)
        before = torch.cumsum(probs, dim=-1) - probs
    for w in warps:
        keep = torch.ones_like(x, dtype=torch.bool)
        if w.top_p < 1.0:
            ranked = before < w.top_p
            ranked[:, 0] = True
            keep = torch.zeros_like(keep).scatter(-1, index, ranked)
        if w.min_p > 0.0:
            xf = x.float()
            top = xf.max(dim=-1, keepdim=True).values
            keep &= (xf >= top + math.log(w.min_p)) | (xf == top)
        out.append(keep)
    return out


def _gumbel_warp_chunk_stats_dense(chunk_logits, toks, draws, warp, edge_margin, stochastic_threshold):
    """``_gumbel_warp_chunk_stats`` over the whole vocabulary: the path without a top-k cut, and the reference."""
    x = chunk_logits.float() / float(warp.t)
    keys = _gumbel_keys(draws, x.device)
    support, tight, loose = _warp_supports(x, [warp, warp.widened(-edge_margin), warp.widened(edge_margin)])
    tight = tight & support
    loose = loose | support
    if _greedy(warp):
        # One token kept: the pick is the argmax (lowest id on a tie), its scores the raw logits alone.
        raw = chunk_logits.float()
        picks = _first_max(raw.masked_fill(~support, float("-inf")))
        best = raw.masked_fill(~tight, float("-inf")).max(dim=-1).values
        own = raw.gather(1, toks.unsqueeze(1)).squeeze(1)
    else:
        picks, _ = gumbel_argmax(x.masked_fill(~support, float("-inf")), keys)
        _, best = gumbel_argmax(x.masked_fill(~tight, float("-inf")), keys)
        own = x.gather(1, toks.unsqueeze(1)).squeeze(1) + gumbel_noise_from_bits(_splitmix_bits(keys, toks))
    exact = picks == toks
    near = -torch.expm1(-(best - own).clamp_min(0.0))
    possible = torch.ones_like(exact) if _greedy(warp) else loose.gather(1, toks.unsqueeze(1)).squeeze(1)
    miss = torch.where(exact, torch.zeros_like(near), torch.where(possible, near, torch.ones_like(near)))
    max_probs = torch.softmax(x.masked_fill(~support, float("-inf")), dim=-1).max(dim=-1).values
    return exact, miss, max_probs < stochastic_threshold


def _cdf_chunk_stats(chunk_logits, toks, draws, *, t, top_k, top_p, full_support,
                     stochastic_threshold):
    """(exact, miss, stochastic) per row under the inverse-CDF draw."""
    if full_support:
        max_probs, lower, upper, mass = _interval_stats_dense(
            chunk_logits, toks, t=t, top_k=top_k, top_p=top_p,
        )
        fallback = torch.zeros_like(mass, dtype=torch.bool)
    else:
        max_probs, lower, upper, mass = _interval_stats_sparse(
            chunk_logits, toks, t=t, top_k=top_k, top_p=top_p,
        )
        fallback = torch.isnan(mass)
    if bool(fallback.any()):
        # kth-value ties reached the window edge: recompute those rows on
        # the full vocab so the sparse path never changes a verdict.
        d_max, d_lower, d_upper, d_mass = _interval_stats_dense(
            chunk_logits[fallback], toks[fallback],
            t=t, top_k=top_k, top_p=top_p,
        )
        max_probs = max_probs.masked_scatter(fallback, d_max)
        lower = lower.masked_scatter(fallback, d_lower)
        upper = upper.masked_scatter(fallback, d_upper)
        mass = mass.masked_scatter(fallback, d_mass)
    stochastic = max_probs < stochastic_threshold
    u = torch.tensor(draws, device=upper.device, dtype=upper.dtype)
    exact = (u >= lower) & (u < upper)
    miss = torch.where(
        u < lower,
        lower - u,
        torch.where(u >= upper, u - upper, torch.zeros_like(u)),
    )
    return exact, miss, stochastic
