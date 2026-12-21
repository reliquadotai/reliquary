"""A session's budgets from its job's and its task's declared limits. No sandbox import: the managed loop's session
terms use it too."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

CUSTOMER_MEMORY_MARGIN_MIN = 512 * 1024**2
CUSTOMER_MEMORY_CEILING = 16 * 1024**3


def task_budgets(budgets: Mapping[str, int], task: Any, *, customer: bool) -> dict[str, int]:
    """``budgets`` raised to the task's declared limits; a customer task's CPU time is its wall time on every CPU
    it declares, and its memory gets a margin (up to ``CUSTOMER_MEMORY_CEILING``)."""
    budgets = dict(budgets)
    for name, value in task.limits.items():
        if name in budgets:
            budgets[name] = max(budgets[name], int(value))
    cpu_millis = getattr(task, "cpu_millis", None)
    if customer and "wall_s" in task.limits and cpu_millis:
        # A Harbor task's 2 h on 4 CPUs is 8 CPU hours: a lower budget would close the run on CPU (infra, redone)
        # before its own limit.
        budgets["cpu_s"] = max(budgets["cpu_s"], -(-budgets["wall_s"] * cpu_millis // 1000))
    if customer and "memory_bytes" in budgets:
        # The gateway sizes the box's room to this budget: a room of exactly the task's memory failed room_oom
        # with an idle agent (2026-12-14, the room's system and the env's services take their share).
        memory = budgets["memory_bytes"]
        budgets["memory_bytes"] = min(CUSTOMER_MEMORY_CEILING,
                                      max(memory, memory + max(CUSTOMER_MEMORY_MARGIN_MIN, memory // 4)))
    return budgets


__all__ = ["CUSTOMER_MEMORY_CEILING", "CUSTOMER_MEMORY_MARGIN_MIN", "task_budgets"]
