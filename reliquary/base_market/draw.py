"""The order's public draw: its nonce, and the audit's view of a job's sequence (``corpus.draw_audit.DrawSpec``)."""
from __future__ import annotations

import hashlib

from reliquary.corpus.draw_audit import DrawSpec
from reliquary.environment.forced_sampling import FORCED_SEED_DOMAIN, Warp
from reliquary.protocol.rl_draw import lease_draw_context

NONCE_DOMAIN = b"reliquary-order-draw-v1"


def order_nonce(order_id: str, prompt_index: int, seed: int | None) -> str:
    """32 hex: the draw of one prompt of an order (``seed`` None: the order has none)."""
    h = hashlib.sha256(NONCE_DOMAIN)
    for part in (str(order_id), str(int(prompt_index)), "" if seed is None else str(int(seed))):
        h.update(b"|" + part.encode())
    return h.hexdigest()[:32]


def audit_spec(nonce: str, rollout_index: int, draw: dict | None, temperature: float, offset: int = 0) -> DrawSpec:
    """The spec of sequence ``rollout_index`` of a job: the lease draw of its nonce, under the job's warp."""
    context = lease_draw_context(nonce, 0, 0)
    warp = Warp(float(temperature)) if not draw else Warp(
        float(draw["t"]), int(draw["top_k"]), float(draw["top_p"]), float(draw["min_p"]))
    args = (context["randomness"], 0, context["checkpoint_hash"], int(rollout_index), FORCED_SEED_DOMAIN, warp)
    return DrawSpec(*args, 0.0, int(offset))
