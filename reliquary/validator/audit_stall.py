"""An order whose audits stopped: audits pending and no new verdict, or no fresh judge snapshot, for
``AUDIT_STALL_SECONDS``. The control flags it (``needs_attention``, reason ``audit_stalled``) for an operator."""
from __future__ import annotations

from collections.abc import Iterable

AUDIT_STALL_SECONDS = 1800.0
AUDIT_STALLED = "audit_stalled"


class AuditStallWatch:
    def __init__(self, stall_seconds: float = AUDIT_STALL_SECONDS) -> None:
        self._stall = float(stall_seconds)
        self._since: dict[str, tuple[int | None, float]] = {}   # job -> (verdicts seen, since when)

    def stalled(self, job_id: str, *, pending: int | None, audited: int | None, now: float) -> bool:
        """``pending`` audits (None: the judge's snapshot is stale) and ``audited`` verdicts so far (None: unknown).
        Stalled once neither moved for the stall period while something was pending or unknown."""
        if pending == 0:
            self._since.pop(job_id, None)
            return False
        last = self._since.get(job_id)
        if last is None or audited != last[0]:
            self._since[job_id] = (audited, now)
            return False
        return now - last[1] >= self._stall

    def keep(self, job_ids: Iterable[str]) -> None:
        """Forget the jobs no longer served."""
        live = set(job_ids)
        for job_id in [j for j in self._since if j not in live]:
            del self._since[job_id]
