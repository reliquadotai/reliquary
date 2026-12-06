"""The payout ledger's daily report: one day's pass, every obligation's state,
the work awaiting audit, and the reconciliation with the chain.

Pure: it is handed the ledger, the pending work and the reconciliation.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
import math
from datetime import date, datetime, timedelta, timezone

from reliquary.ledger.obligations import (
    RAO_PER_ALPHA,
    ArchiveRef,
    LEDGER_STATES,
    Ledger,
    Obligation,
    PayTerms,
    PendingWork,
    RatePolicy,
    archive_parts,
    by_hotkey,
    pay_instant,
    state_at,
)

REPORT_SCHEMA = "reliquary/obligation-report/v1"


SETTLEMENT_DEBTS = "debts_by_coldkey"
OUTSTANDING_DEBTS = "outstanding_debts_by_coldkey"
DEBT_OBSERVED_AT = "outstanding_debts_observed_at"


def _nonnegative_number(value) -> bool:
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def _debt_totals(rows: Mapping) -> dict[str, float]:
    totals = {"alpha": [], "pool_share": []}
    if not isinstance(rows, Mapping):
        raise ValueError("contract debt rows must be a mapping")
    for row in rows.values():
        if not isinstance(row, Mapping):
            raise ValueError("contract debt row must be a mapping")
        if "alpha" in row and "share" not in row:
            unit, amount = "alpha", row["alpha"]
        elif "alpha" not in row and row.get("unit") == "pool_share":
            unit, amount = "pool_share", row.get("share")
        else:
            raise ValueError("contract debt row must record one supported unit")
        if not _nonnegative_number(amount):
            raise ValueError("invalid contract debt amount")
        totals[unit].append(amount)
    return {unit: math.fsum(values) for unit, values in totals.items()}


def contract_debt_summary(archives: Iterable[ArchiveRef]) -> dict | None:
    """Report settlement deductions and the latest recorded balance per task."""
    lifetime_deductions = []
    snapshots: dict[str, tuple[float, Mapping]] = {}
    legacy = unavailable = 0
    for ref, _ in archive_parts(archives):
        doc = ref.document
        if SETTLEMENT_DEBTS in doc:
            lifetime_deductions.append(_debt_totals(doc[SETTLEMENT_DEBTS]))
        if OUTSTANDING_DEBTS not in doc:
            unavailable += doc.get("pricing") == "contract"
            continue
        observed = doc.get(DEBT_OBSERVED_AT)
        if observed is None:
            legacy += 1
            continue
        if not _nonnegative_number(observed):
            raise ValueError("invalid contract debt observation time")
        balance = doc[OUTSTANDING_DEBTS]
        previous = snapshots.get(ref.task_id)
        if previous is None or observed > previous[0]:
            snapshots[ref.task_id] = observed, balance
        elif observed == previous[0] and balance != previous[1]:
            raise ValueError("conflicting contract debt snapshots at the same observation time")
    if not (lifetime_deductions or snapshots or legacy or unavailable):
        return None
    return {
        "reported_settlement_deductions": {unit: math.fsum(row[unit] for row in lifetime_deductions)
                                           for unit in ("alpha", "pool_share")},
        "last_observed_balances": [
            {"task_id": task, "observed_at": observed, **_debt_totals(balance)}
            for task, (observed, balance) in sorted(snapshots.items())
        ],
        "legacy_balance_archives": legacy,
        "unavailable_balance_archives": unavailable,
    }


def iso(t: float | None) -> str | None:
    return None if t is None else datetime.fromtimestamp(float(t), tz=timezone.utc).isoformat()


def daily_report(ledger: Ledger, *, now: float, pay_day: date, terms: PayTerms, rates: RatePolicy,
                 pending: Iterable[PendingWork] = (), reconciliation: Mapping | None = None,
                 sources: Mapping | None = None, floored_tasks: Sequence[str] = (),
                 collector_tasks: Iterable[str] = ()) -> dict:
    """The report of the pass of ``pay_day`` as seen at ``now``: before the pass
    it is a preview (more may settle in time to join it). The weights pay the
    obligations of native-rail tasks; only those of ``collector_tasks`` are a
    payer's to pay, and the pass says which is which."""
    collector = {str(task) for task in collector_tasks}
    visible = ledger.visible_at(now)
    at = pay_instant(pay_day, terms)
    in_pass = [o for o in visible if o.due_at == at]
    by_rail = {"native": [o for o in in_pass if o.task_id not in collector],
               "collector": [o for o in in_pass if o.task_id in collector]}
    owed = by_hotkey(in_pass)
    by_order: dict[str, int] = defaultdict(int)
    # What the pass pays for: corpus tokens, RL rollouts (``rl_rollouts``), or a period share.
    by_unit: dict[str, dict[str, int]] = defaultdict(lambda: {"obligations": 0, "rao": 0})
    for obligation in in_pass:
        by_order[obligation.task_id] += obligation.amount_rao
        by_unit[obligation.unit_type]["obligations"] += 1
        by_unit[obligation.unit_type]["rao"] += obligation.amount_rao
    states = {state: {"obligations": 0, "rao": 0} for state in LEDGER_STATES}
    for obligation in visible:
        row = states[state_at(obligation, now)]
        row["obligations"] += 1
        row["rao"] += obligation.amount_rao
    late = [o for o in in_pass if o.work_day + timedelta(days=terms.lag_days) < pay_day]
    ids = Counter(o.obligation_id for o in ledger.obligations)
    pending = list(pending)
    return {
        "schema": REPORT_SCHEMA,
        "mode": "ledger",
        "as_of": float(now),
        "as_of_utc": iso(now),
        "terms": terms.to_dict(),
        "rate": rates.to_dict(),
        "pass": {
            "day": pay_day.isoformat(), "at": at, "at_utc": iso(at), "preview": now < at,
            "obligations": len(in_pass), "rao": sum(owed.values()),
            "alpha": sum(owed.values()) / RAO_PER_ALPHA, "hotkeys": len(owed),
            "work_days": sorted({o.work_day.isoformat() for o in in_pass}),
            "late_obligations": len(late),
            "by_hotkey": [{"hotkey": hotkey, "rao": rao, "alpha": rao / RAO_PER_ALPHA}
                          for hotkey, rao in sorted(owed.items(), key=lambda kv: (-kv[1], kv[0]))],
            "by_order": [{"task_id": task, "rail": "collector" if task in collector else "native", "rao": rao,
                          "alpha": rao / RAO_PER_ALPHA}
                         for task, rao in sorted(by_order.items(), key=lambda kv: (-kv[1], kv[0]))],
            "by_unit": dict(sorted(by_unit.items())),
            "by_rail": {rail: {"obligations": len(rows), "rao": sum(o.amount_rao for o in rows),
                               "paid_by": "the weights" if rail == "native" else "the collector (a payer)"}
                        for rail, rows in by_rail.items()},
        },
        "rate_sources": dict(sorted(Counter(o.rate_source for o in visible).items())),
        "states": states,
        "pending_audit": {
            "items": [p.to_dict(now, terms) for p in pending],
            "escalate": sum(1 for p in pending if p.escalate_at(now, terms)),
        },
        "checks": {
            "obligation_ids_unique": all(count == 1 for count in ids.values()),
            "states_beyond_due": sum(1 for o in visible if state_at(o, now) not in LEDGER_STATES),
        },
        "anomalies": [dict(a) for a in ledger.anomalies],
        "incentive_floor_tasks": list(floored_tasks),
        "reconciliation": None if reconciliation is None else dict(reconciliation),
        "sources": dict(sources or {}),
    }


def obligation_rows(obligations: Iterable[Obligation], now: float) -> list[dict]:
    """Every obligation with its state at ``now``, for ``obligations-<day>.jsonl``."""
    return [{**o.to_dict(), "state": state_at(o, now)} for o in obligations if o.earned_at <= now]


def render_text(report: Mapping, *, top: int = 15) -> str:
    """A short human summary of a report."""
    lines = []
    pay = report["pass"]
    head = "PREVIEW of the pass" if pay["preview"] else "Pass"
    lines.append(f"{head} of {pay['day']} at {pay['at_utc']} (ledger only: nothing is paid here)")
    rails = pay["by_rail"]
    lines.append(f"  native rail (paid by the weights): {rails['native']['obligations']} obligations; collector "
                 f"rail (the payer's to pay): {rails['collector']['obligations']} obligations")
    lines.append(f"  {pay['obligations']} obligations, {pay['hotkeys']} hotkeys, {pay['alpha']:.9f} alpha "
                 f"({pay['rao']} rao); work days {', '.join(pay['work_days']) or '-'}; "
                 f"{pay['late_obligations']} late")
    if pay.get("by_unit"):
        lines.append("  by unit: " + ", ".join(f"{unit} {row['obligations']} ({row['rao'] / RAO_PER_ALPHA:.9f} alpha)"
                                               for unit, row in pay["by_unit"].items()))
    for row in pay["by_hotkey"][:top]:
        lines.append(f"    {row['hotkey']}  {row['alpha']:.9f}")
    if len(pay["by_hotkey"]) > top:
        lines.append(f"    ... {len(pay['by_hotkey']) - top} more")
    states = report["states"]
    lines.append("States as of " + report["as_of_utc"] + ": " + ", ".join(
        f"{state} {row['obligations']} ({row['rao'] / RAO_PER_ALPHA:.6f} alpha)" for state, row in states.items()))
    pending = report["pending_audit"]
    lines.append(f"Awaiting audit: {len(pending['items'])} item(s), {pending['escalate']} past the escalation age")
    for item in pending["items"][:top]:
        age = item["age_seconds"]
        lines.append(f"    {item['job_id']} {item['reason']} period {item['work_period']} "
                     f"age {'?' if age is None else f'{age / 3600:.1f} h'}"
                     + (f" submissions {item['submissions_awaiting']}" if item["submissions_awaiting"] else "")
                     + (f" held {item['held']}" if item["held"] else "")
                     + (" ESCALATE" if item["escalate"] else ""))
    if report["rate_sources"]:
        lines.append("Valued at: " + ", ".join(f"{source} {count}" for source, count in report["rate_sources"].items()))
    if report["anomalies"]:
        kinds = Counter(a["kind"] for a in report["anomalies"])
        lines.append("Anomalies: " + ", ".join(f"{kind} {count}" for kind, count in sorted(kinds.items())))
    if debts := report.get("contract_debts"):
        deductions = debts["reported_settlement_deductions"]
        lines.append(f"Contract debts in archives (read-only): {deductions['alpha']:.9f} alpha and "
                     f"{deductions['pool_share']:.9f} pool share reported as deducted at settlement; "
                     f"{len(debts['last_observed_balances'])} dated balances; "
                     f"{debts['legacy_balance_archives']} older archives without observation time, "
                     f"{debts['unavailable_balance_archives']} archives without an available balance.")
    recon = report.get("reconciliation")
    if recon:
        window, crit, totals = recon["window"], recon["criterion"], recon["totals"]
        lines.append(f"Reconciliation {iso(window['start'])} .. {iso(window['end'])}: {window['epochs']} epochs, "
                     f"lag {window['lag_epochs']} epoch(s)"
                     + (" (HISTORY TOO SHORT)" if window["history_too_short"] else ""))
        gap = totals["gap"]
        lines.append(f"  expected {totals['expected_alpha']:.6f} alpha, on-chain {totals['onchain_alpha']:.6f} "
                     f"alpha, gap {'-' if gap is None else f'{gap:+.3%}'}; on-chain unscheduled "
                     f"{totals['onchain_unscheduled_alpha']:.6f}; owner burned {totals['owner_burned_alpha']:.3f}")
        lines.append(f"  criterion |gap| <= {crit['tolerance']:.1%}: {crit['hotkeys_within']}/{crit['hotkeys_checked']} "
                     f"hotkeys within -> {'PASS' if crit['pass'] else 'FAIL'}")
        if recon.get("fixed_share"):
            lines.append(f"  fixed share: {recon['fixed_share']['note']}")
        lines.append("  lag fit (summed |gap| / expected): " + ", ".join(
            f"{lag}: {'-' if value is None else f'{value:.3%}'}" for lag, value in recon["lag_fit"].items()))
        for row in recon["hotkeys"][:top]:
            gap = row["gap"]
            lines.append(f"    {row['hotkey']}  expected {row['expected_alpha']:.6f}  on-chain "
                         f"{row['onchain_alpha']:.6f}  gap {'-' if gap is None else f'{gap:+.3%}'}")
    return "\n".join(lines)


__all__ = ["REPORT_SCHEMA", "daily_report", "iso", "obligation_rows", "render_text"]
