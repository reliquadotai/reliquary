"""Produce only aggregate owner metrics from the independent, read-only watch."""
from __future__ import annotations

import functools
import json
import os
import sys
import tempfile
from pathlib import Path

from reliquary.ledger.obligations import DUE, RATE_FROZEN, UNIT_OUTPUT_TOKENS
from reliquary.ledger.plan_check import ArchiveChain, COLLECTOR_RAIL, Plan
from reliquary.ledger.payout_chain import ChainReadError


def summary(plan: Plan) -> dict:
    if plan.alerts:
        raise ValueError("payment evidence was not reconciled")
    groups = {key: dict(amountRao=0, measuredTokens=0, missingTokenCounts=0, obligations=0)
              for key in ("due", "paid", "held")}
    for oid, obligation in plan.obligations.items():
        first = plan.rails.get(obligation.task_id)
        if first is None or obligation.work_period < first or obligation.archived_rail not in (None, COLLECTOR_RAIL):
            continue
        if obligation.rate_source != RATE_FROZEN:
            raise ValueError("collector valuation incomplete")
        if oid in plan.paid:
            key = "paid"
        elif obligation.task_id in plan.contract_holds or obligation.state_at(plan.head_time) != DUE:
            key = "held"
        else:
            key = "due"
        group = groups[key]
        group["obligations"] += 1
        group["amountRao"] += obligation.amount_rao
        if obligation.units is None or obligation.unit_type != UNIT_OUTPUT_TOKENS:
            group["missingTokenCounts"] += 1
        else:
            group["measuredTokens"] += obligation.units
    for group in groups.values():
        for k in ("amountRao", "measuredTokens"):
            group[k] = str(group[k])
    return {"schemaVersion": 1, "head": plan.head, "observedAt": round(plan.head_time * 1000), **groups}


class ReportingArchive(ArchiveChain):
    """Decode each historical payment block under its own runtime in this report's process."""

    async def _block(self, number: int):
        from reliquary.infrastructure.chain import read_block

        block = await self._read(read_block(self.subtensor.substrate, await self._hash(number)))
        if not block:
            raise ChainReadError(f"block {number} could not be fetched")
        return block


def main(target: Path) -> int:
    from reliquary import constants
    from reliquary.ledger import watch
    from scripts import payout_watch_r2_bundle as bundle

    args = ["--collector-coldkey", constants.PAYOUT_COLDKEY, "--collector-hotkey", constants.PAYOUT_HOTKEY,
            "--network", "finney", "--archives", "r2", "--payer", os.environ["PAYER"],
            "--base-url", os.environ["RECEIPTS"], "--max-open", os.environ["MAX_OPEN"], "--json"]
    reports = []
    # The private file contains the watch diagnostics and disappears when this process completes.
    with tempfile.TemporaryDirectory() as scratch:
        run = functools.partial(watch._run, archive_reader=ReportingArchive,
                                observe_plan=lambda plan: reports.append(summary(plan)))
        bundle.main([str(Path(scratch) / "watch.json"), *args], run=run)
    if len(reports) != 1:
        print("No fully reconciled observation available.", file=sys.stderr)
        return 1
    target.write_text(json.dumps(reports[0]), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1])))
