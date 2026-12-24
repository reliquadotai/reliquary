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

``set_many([(tokens, canonical, rows, prompt_len), ...])`` claims several sequences for batched forwards (right-padded
or packed, as ``corpus_audit.batch_completion_hidden_states`` builds them). Each forward finds its sequences by
their tokens, so the caller need not know how they were grouped; a sequence it does not hold is refused.
``stats_of(i)``: entry ``i``'s ``stats()`` from the last forward that held it.
"""
from __future__ import annotations

import types

import torch
import torch.nn.functional as F
from torch import nn

from reliquary.shared.modeling import VISION_AUDIT_MARK


def _batch_of(args: tuple, kwargs: dict) -> int | None:
    for name in ("input_ids", "inputs_embeds"):
        value = kwargs.get(name)
        if value is not None:
            return int(value.shape[0])
    if args and isinstance(args[0], torch.Tensor):
        return int(args[0].shape[0])
    return None


def _decoder(model: nn.Module) -> nn.Module:
    """The module a text forward calls (``corpus_audit._decoder``): on a checkpoint loaded with its vision tower,
    its language model alone."""
    decoder = model.model if hasattr(model, "model") else model.get_decoder()
    return decoder.language_model if getattr(model, VISION_AUDIT_MARK, False) else decoder


def _segments(input_ids: torch.Tensor, attention_mask, position_ids) -> list[tuple[int, list[int]]]:
    """``(first flattened row, tokens)`` of each sequence in a forward: one per padded row, or, in one packed row,
    one per run of positions restarting at 0."""
    batch, width = input_ids.shape
    ids = input_ids.tolist()
    if batch == 1 and position_ids is not None:
        positions = position_ids.reshape(-1).tolist()
        starts = [n for n, p in enumerate(positions) if p == 0] or [0]
        ends = starts[1:] + [width]
        return [(a, ids[0][a:b]) for a, b in zip(starts, ends)]
    lengths = attention_mask.sum(dim=1).tolist() if attention_mask is not None else [width] * batch
    return [(b * width, ids[b][:int(n)]) for b, n in enumerate(lengths)]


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
        self._hooks: list = []
        # Several sequences (``set_many``): entries, their tokens' index, this forward's plan and the stats so far.
        self._many: list[tuple[torch.Tensor, int, int]] | None = None    # (claim uint8 (rows, layers, top_k), rows, prompt_len)
        self._by_tokens: dict[tuple, int] = {}
        self._plan: dict | None = None
        self._layer_flags: dict[int, torch.Tensor] = {}
        self._entry_stats: dict[int, tuple[int, int]] = {}

    # ---- context ---------------------------------------------------------------------------------------------
    def __enter__(self) -> "RouterReplay":
        for layer, router in enumerate(self.routers):
            self._saved.append((router, vars(router).get("forward")))
            router.forward = types.MethodType(self._router_forward(layer), router)
        self._hooks.append(self.model.register_forward_pre_hook(self._before_forward, with_kwargs=True))
        decoder = _decoder(self.model)
        self._hooks.append(decoder.register_forward_pre_hook(self._plan_forward, with_kwargs=True))
        self._hooks.append(decoder.register_forward_hook(self._after_forward))
        return self

    def __exit__(self, *exc) -> None:
        for router, previous in self._saved:
            if previous is None:
                vars(router).pop("forward", None)
            else:
                router.forward = previous
        self._saved.clear()
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()

    # ---- the claim -------------------------------------------------------------------------------------------
    def _parse(self, canonical: bytes, rows: int, prompt_len: int) -> torch.Tensor:
        layers = len(self.routers)
        if len(canonical) != rows * layers * self.top_k:
            raise ValueError(f"{len(canonical)} bytes != rows {rows} x layers {layers} x top_k {self.top_k}")
        if not 1 <= prompt_len <= rows:
            raise ValueError(f"prompt_len {prompt_len} must be in 1..rows ({rows})")
        claim = torch.frombuffer(bytearray(canonical), dtype=torch.uint8).reshape(rows, layers, self.top_k)
        experts = int(self.routers[0].num_experts)
        if claim.numel() and int(claim.max()) >= experts:
            raise ValueError(f"expert id past {experts - 1}")
        return claim

    def set(self, canonical: bytes, rows: int, prompt_len: int) -> None:
        """The routing to replay on the next forwards: ``rows`` rows of canonical bytes, the completion starting
        at token ``prompt_len``."""
        claim = self._parse(canonical, rows, prompt_len).long()
        self.clear()
        self._claim, self._prompt_len = claim, int(prompt_len)

    def set_many(self, entries) -> None:
        """Several sequences to replay, each ``(tokens, canonical, rows, prompt_len)``, found in each forward by
        their tokens (two entries with the same tokens are refused: a forward could not tell them apart)."""
        self.clear()
        many, by_tokens = [], {}
        for n, (tokens, canonical, rows, prompt_len) in enumerate(entries):
            if rows > len(tokens):
                raise ValueError(f"entry {n}: {rows} routing rows for {len(tokens)} tokens")
            key = tuple(int(t) for t in tokens)
            if key in by_tokens:
                raise ValueError(f"entries {by_tokens[key]} and {n} hold the same tokens")
            by_tokens[key] = n
            many.append((self._parse(canonical, rows, prompt_len), int(rows), int(prompt_len)))
        self._many, self._by_tokens = many, by_tokens

    def clear(self) -> None:
        """Forwards route with the model's own top-k again."""
        self._claim, self._on_device, self._over, self._cells, self._row_over = None, {}, {}, {}, {}
        self._many, self._by_tokens, self._plan, self._layer_flags, self._entry_stats = None, {}, None, {}, {}

    def stats(self) -> tuple[int, int]:
        if self._claim is None or len(self._over) != len(self.routers):
            raise RuntimeError("no replayed forward since the last set()")
        over = int(sum(int(v) for v in self._over.values()))
        return over, int(sum(self._cells.values()))

    def stats_of(self, entry: int) -> tuple[int, int]:
        """Entry ``entry``'s ``(cells_over, cells)`` from the last forward that held it."""
        if self._many is None or entry not in self._entry_stats:
            raise RuntimeError(f"no replayed forward of entry {entry} since the last set_many()")
        return self._entry_stats[entry]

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
        if self._many is not None:
            return
        batch = _batch_of(args, kwargs)
        if batch is not None and batch > 1:
            raise ValueError(f"the router replay takes one sequence per forward, got a batch of {batch}")
        self._over, self._cells, self._row_over = {}, {}, {}

    def _plan_forward(self, _module, args, kwargs):
        """Several sequences: where each of this forward's sequences sits, its claimed rows and its completion rows."""
        if self._many is None:
            return
        ids = kwargs.get("input_ids")
        if ids is None and args and isinstance(args[0], torch.Tensor):
            ids = args[0]
        if ids is None:
            raise ValueError("the router replay needs the forward's input_ids")
        segments = _segments(ids, kwargs.get("attention_mask"), kwargs.get("position_ids"))
        layers = len(self.routers)
        total = int(ids.numel())
        claim = torch.zeros((total, layers, self.top_k), dtype=torch.uint8)
        claimed = torch.zeros(total, dtype=torch.bool)
        rows_at, claim_at, entries = [], [], []
        for start, tokens in segments:
            entry = self._by_tokens.get(tuple(tokens))
            if entry is None:
                raise ValueError(f"a forward holds a {len(tokens)}-token sequence the replay was not given")
            own, rows, prompt_len = self._many[entry]
            claim[start:start + rows] = own
            claimed[start:start + rows] = True
            first = prompt_len - 1
            rows_at.append(torch.arange(start + first, start + rows))
            claim_at.append(own[first:rows])
            entries.append((entry, rows - first))
        device = ids.device
        self._plan = {
            "claim": claim.to(device), "claimed": claimed.to(device),
            "rows": torch.cat(rows_at).to(device), "completion": torch.cat(claim_at).to(device),
            "entries": entries,
        }
        self._layer_flags = {}

    def _after_forward(self, _module, _args, _output):
        plan = self._plan
        if self._many is None or plan is None:
            return
        if len(self._layer_flags) != len(self.routers):
            raise RuntimeError("a replayed forward skipped a router")
        per_row = torch.stack([self._layer_flags[n] for n in range(len(self.routers))]).sum(dim=0).cpu()
        at = 0
        for entry, count in plan["entries"]:
            self._entry_stats[entry] = (int(per_row[at:at + count].sum()), count * len(self.routers))
            at += count
        self._plan, self._layer_flags = None, {}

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
            plan = replay._plan
            if replay._many is not None and plan is not None:
                if hidden.shape[0] != plan["claimed"].shape[0]:
                    raise ValueError(f"{hidden.shape[0]} router rows, {plan['claimed'].shape[0]} tokens planned")
                indices = torch.where(plan["claimed"][:, None], plan["claim"][:, layer].long(), indices)
                claimed = plan["completion"][:, layer].long()
                replay._layer_flags[layer] = replay._flags(logits[plan["rows"]].float(), claimed)
            elif replay._claim is not None:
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

    def _flags(self, logits: torch.Tensor, claimed: torch.Tensor) -> torch.Tensor:
        low = logits.gather(1, claimed).min(dim=-1).values
        high = logits.scatter(1, claimed, float("-inf")).max(dim=-1).values
        return ((high - low).clamp(min=0) > self.inv_epsilon).detach()

    def _measure(self, layer: int, logits: torch.Tensor, claimed: torch.Tensor) -> None:
        rows = self._flags(logits, claimed)
        self._row_over[layer] = rows
        self._over[layer] = rows.sum()
        self._cells[layer] = int(claimed.shape[0])
