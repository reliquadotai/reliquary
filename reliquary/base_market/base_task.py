"""The base task as background work on a base market (LoRA market phase 2b, design 2026-12-18 section 7).

* **Supply:** unchanged. The admin's base plan walks the stock shards one at a time (``admin/base_supply.py``); a
  shard's order on a model listed in ``RELIQUARY_BASE_MARKETS`` goes through the market intake like any order there
  (prompts rendered to token ids at our side with the base's chat template, ``base_market: true``), so the plan's
  model is the one setting that moves the base task between the order control and a market. One registry entry per
  shard, served by one of the two (the order control refuses ``base_market`` entries): no shard is generated twice.
* **Generation:** the market's own base, the plan's sampling (Qwen4's own generation config: temperature 1.0,
  top-k 20, top-p 0.95, thinking on), a forced draw per (shard, prompt) like any market order.
* **Class:** ``background``: the scheduler gives it only the space client jobs leave (at most a quarter of a
  miner's free tokens while a client job waits); it is no committed work (``BaseMarket.paces``).
* **Audit:** the market's coordinator at the entry's ``audit_q`` (0.02), after the market's probation.
* **Pay:** nothing at the miner's offer: each sequence is recorded in output tokens at no price, and the order's
  settler is the base one (cap 0: the archive pays nothing itself and lists ``tokens_by_hotkey``), which the
  weight setter's fixed share reads (``WeightOnlyValidator._fixed_share_split``), as for the order control's.
* **End:** once its source is drained the market retires the entry (``corpus_autoclose.retire_base``, the order
  control's own write), and the plan's next shard is created.
"""
from __future__ import annotations

import logging
import time

logger = logging.getLogger(__name__)

BACKGROUND = "background"


def is_base_task(task) -> bool:
    """A base order (pricing ``base``) its base market serves."""
    from reliquary.corpus.token_auction import PRICING_BASE, PRICING_PARAM

    params = getattr(task, "params", None) or {}
    return params.get("base_market") is True and params.get(PRICING_PARAM) == PRICING_BASE


def base_task_pay(task, *, records, archives, oldest_pending, clock=time.time):
    """The base task's pay path: the base settler (archives its tokens per hotkey, pays nothing itself), never pay
    as bid."""
    from reliquary.tinker_market.__main__ import Pay

    return Pay(task, records=records, clock=clock, oldest_pending=oldest_pending, archives=archives,
               settler_kw={"base": True})


async def retire(task_id: str, job_id: str) -> None:
    """Retire a drained base task (the order control's write); already retired or replaced counts as done."""
    from reliquary.validator.corpus_autoclose import AlreadyClosed, retire_base

    try:
        await retire_base(task_id, job_id)
    except AlreadyClosed as exc:
        logger.info("base task %s: not retired here: %s", task_id, exc)
        return
    logger.info("base task %s retired: job %s drained on its base market", task_id, job_id)
