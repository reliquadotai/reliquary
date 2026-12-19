"""The HF auditor's router replay on a replayed MoE base, and its per-sequence statistic.

``RouterReplay(model, inv_epsilon=...)`` patches the forward of every module whose class name ends with
``TopKRouter`` (one per MoE layer, in module order) for the life of the ``with`` block. After
``set(canonical, rows, prompt_len)``, a forward of one sequence routes rows ``0..rows-1`` to the claimed experts
(canonical bytes of ``reliquary.moe.routing``); later rows keep the model's own top-k. Gating weights are the
router softmax at the routed experts, renormalised when the router's ``norm_topk_prob`` is set.

``stats()`` after a forward: ``(cells_over, cells)`` over the completion rows (``prompt_len-1 .. rows-1``) times
the layers, where a cell is over when ``inv = max(logit of an unclaimed expert) - min(logit of a claimed expert)``,
clamped at 0, exceeds ``inv_epsilon``; ``stats_between(lo, hi)``: the same over rows ``lo .. hi-1`` alone (an
episode's turn).
"""
from __future__ import annotations

import types

import torch
import torch.nn.functional as F
from torch import nn


def _batch_of(args: tuple, kwargs: dict) -> int | None:
    for name in ("input_ids", "inputs_embeds"):
        value = kwargs.get(name)
        if value is not None:
            return int(value.shape[0])
    if args and isinstance(args[0], torch.Tensor):
        return int(args[0].shape[0])
    return None


class RouterReplay:
    def __init__(self, model: nn.Module, *, inv_epsilon: float) -> None:
        self.model = model
        self.inv_epsilon = float(inv_epsilon)
        self.routers = [m for m in model.modules() if type(m).__name__.endswith("TopKRouter")]
        if not self.routers:
            raise ValueError("no TopKRouter module in the model")
        self.top_k = int(self.routers[0].top_k)
        self._claim: torch.Tensor | None = None       # (rows, layers, top_k) int64, on the CPU
        self._on_device: dict[torch.device, torch.Tensor] = {}
        self._prompt_len = 0
        self._over: dict[int, torch.Tensor] = {}       # layer -> cells over in this forward
        self._row_over: dict[int, torch.Tensor] = {}   # layer -> per completion row: over or not
        self._cells: dict[int, int] = {}
        self._saved: list[tuple[nn.Module, object]] = []
        self._hook = None

    # ---- context ---------------------------------------------------------------------------------------------
    def __enter__(self) -> "RouterReplay":
        for layer, router in enumerate(self.routers):
            self._saved.append((router, vars(router).get("forward")))
            router.forward = types.MethodType(self._router_forward(layer), router)
        self._hook = self.model.register_forward_pre_hook(self._before_forward, with_kwargs=True)
        return self

    def __exit__(self, *exc) -> None:
        for router, previous in self._saved:
            if previous is None:
                vars(router).pop("forward", None)
            else:
                router.forward = previous
        self._saved.clear()
        if self._hook is not None:
            self._hook.remove()
            self._hook = None

    # ---- the claim -------------------------------------------------------------------------------------------
    def set(self, canonical: bytes, rows: int, prompt_len: int) -> None:
        """The routing to replay on the next forwards: ``rows`` rows of canonical bytes, the completion starting
        at token ``prompt_len``."""
        layers = len(self.routers)
        if len(canonical) != rows * layers * self.top_k:
            raise ValueError(f"{len(canonical)} bytes != rows {rows} x layers {layers} x top_k {self.top_k}")
        if not 1 <= prompt_len <= rows:
            raise ValueError(f"prompt_len {prompt_len} must be in 1..rows ({rows})")
        claim = torch.frombuffer(bytearray(canonical), dtype=torch.uint8).reshape(rows, layers, self.top_k).long()
        experts = int(self.routers[0].num_experts)
        if claim.numel() and int(claim.max()) >= experts:
            raise ValueError(f"expert id past {experts - 1}")
        self._claim, self._on_device, self._prompt_len = claim, {}, int(prompt_len)
        self._over, self._cells, self._row_over = {}, {}, {}

    def clear(self) -> None:
        """Forwards route with the model's own top-k again."""
        self._claim, self._on_device, self._over, self._cells, self._row_over = None, {}, {}, {}, {}

    def stats(self) -> tuple[int, int]:
        if self._claim is None or len(self._over) != len(self.routers):
            raise RuntimeError("no replayed forward since the last set()")
        over = int(sum(int(v) for v in self._over.values()))
        return over, int(sum(self._cells.values()))

    def stats_between(self, lo: int, hi: int) -> tuple[int, int]:
        """``stats()`` over rows ``lo .. hi-1`` (inside the completion rows)."""
        if self._claim is None or len(self._row_over) != len(self.routers):
            raise RuntimeError("no replayed forward since the last set()")
        first = self._prompt_len - 1
        if not first <= lo <= hi <= first + len(self._row_over[0]):
            raise ValueError(f"rows {lo}..{hi} outside the completion rows")
        over = int(sum(int(v[lo - first:hi - first].sum()) for v in self._row_over.values()))
        return over, (hi - lo) * len(self._row_over)

    # ---- hooks -----------------------------------------------------------------------------------------------
    def _before_forward(self, _module, args, kwargs):
        batch = _batch_of(args, kwargs)
        if batch is not None and batch > 1:
            raise ValueError(f"the router replay takes one sequence per forward, got a batch of {batch}")
        self._over, self._cells, self._row_over = {}, {}, {}

    def _claimed(self, layer: int, device: torch.device) -> torch.Tensor:
        claim = self._on_device.get(device)
        if claim is None:
            claim = self._on_device[device] = self._claim.to(device)
        return claim[:, layer]

    def _router_forward(self, layer: int):
        replay = self

        def forward(router, hidden_states):
            hidden = hidden_states.reshape(-1, router.hidden_dim)
            logits = F.linear(hidden, router.weight)
            probs = torch.softmax(logits, dtype=torch.float, dim=-1)
            indices = torch.topk(probs, router.top_k, dim=-1).indices
            if replay._claim is not None:
                claim = replay._claimed(layer, hidden.device)
                rows = claim.shape[0]
                if hidden.shape[0] < rows:
                    raise ValueError(f"{hidden.shape[0]} tokens in the forward, {rows} routing rows claimed")
                indices = indices.clone()
                indices[:rows] = claim
                replay._measure(layer, logits[replay._prompt_len - 1:rows].float(),
                                claim[replay._prompt_len - 1:])
            weights = probs.gather(1, indices)
            if getattr(router, "norm_topk_prob", False):
                weights = weights / weights.sum(dim=-1, keepdim=True)
            return logits, weights.to(logits.dtype), indices

        return forward

    def _measure(self, layer: int, logits: torch.Tensor, claimed: torch.Tensor) -> None:
        low = logits.gather(1, claimed).min(dim=-1).values
        high = logits.scatter(1, claimed, float("-inf")).max(dim=-1).values
        inv = (high - low).clamp(min=0)
        rows = (inv > self.inv_epsilon).detach()
        self._row_over[layer] = rows
        self._over[layer] = rows.sum()
        self._cells[layer] = int(claimed.shape[0])
