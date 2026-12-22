"""Private, task-bound readiness and drainage for one supervised local training runtime."""
from __future__ import annotations

from collections.abc import Mapping


def requires_owned_training_runtime(order: object) -> bool:
    """Quote-bound declarations belong exclusively to the operator-owned supervisor."""
    return isinstance(order, Mapping) and any(key in order for key in ("quote_id", "quote_sha256", "billing_basis"))
