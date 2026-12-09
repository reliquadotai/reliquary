"""``reliquary ledger``: the payout ledger and its payer.

``reliquary ledger report`` builds the obligations of the settled period
archives, the pass of one UTC day (J+1 at 12:00 by default), the work awaiting
audit, and the reconciliation of the last days with the miner incentive the
chain paid. It reads the bucket (list and get), the public order routes and
the chain; it writes only the local files under ``--out``.

``reliquary ledger pay`` runs one pass of the payer (``payout``) over the same
obligations: a dry run unless ``--execute`` is given with the collector's
wallet, and then only for tasks the registry puts on the collector rail, at
the approved terms (J+1 at 12:00 UTC, frozen rates, the bucket's archives,
the clock's time). ``journal-init``, ``settle``, ``clear-held`` and
``find-nonce`` are the person's side of the payer: starting or re-aligning
its journal, deciding a batch that stopped it, clearing a refused coldkey,
and reading what took a nonce.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import os
import re
import time
from collections.abc import Mapping
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import typer

ledger_app = typer.Typer(
    name="ledger",
    help="Payout ledger: miner obligations due at J+1, computed read-only (it pays nothing)",
    no_args_is_help=True,
)

FIRST_SEEN_FILE = "pending_first_seen.json"
# Where the payer keeps its one journal and its receipts on the machine it runs on (the owner's, for the pilot).
DEFAULT_JOURNAL = "~/.reliquary/payout/journal.sqlite"
DEFAULT_RECEIPTS = "~/.reliquary/payout/receipts"
# The approved terms of a pass (J+1, 12:00 UTC, no extra hold): the only ones an execution pays at.
# ``announce_lead_hours``: how long before it is due a payer whose proxy has a delay announces a batch. 0, the
# approved value: a batch is announced at the pass it is due at, J+1, its amounts fixed then as they are with
# no delay, and lands at the pass of J+2, once the delay has passed. Announcing ahead would fix amounts of a
# work day that has not ended.
APPROVED_TERMS = {"lag_days": 1, "pay_at": "12:00", "hold_hours": 0.0, "announce_lead_hours": 0.0}
# What a pass exits with besides 0 (nothing to look at) and an error's 1: it stopped and a person must read
# its receipt; another pass holds the journal, and this one did nothing.
EXIT_STOPPED, EXIT_BUSY = 3, 4
# verify-receipts: nothing contradicts the receipts, and a block they name could not be read.
EXIT_INCOMPLETE = 5
# The credentials an unattended pass publishes its receipts with: ones that can write the public payouts
# prefix and nothing else, read from variables of their own so that nothing else in the pass uses them.
PUBLISH_KEY_VARIABLES = ("RELIQUARY_PAYOUT_PUBLISH_ACCESS_KEY_ID", "RELIQUARY_PAYOUT_PUBLISH_SECRET_ACCESS_KEY")
# Their session token, when they are temporary credentials (issued for a time, for that prefix alone). Unset or
# empty: none. The token of the bucket's reading credentials (R2_SESSION_TOKEN) is never taken in its place.
PUBLISH_TOKEN_VARIABLE = "RELIQUARY_PAYOUT_PUBLISH_SESSION_TOKEN"
# The storage account they publish in, when it is not the one the archives are read in (R2_ACCOUNT_ID): an R2
# account id, 32 hexadecimal characters. Unset or empty: R2_ACCOUNT_ID's, as before. It is never said: an error
# whose text names it is said without it (``plan_check.redact``).
PUBLISH_ACCOUNT_VARIABLE = "RELIQUARY_PAYOUT_PUBLISH_ACCOUNT_ID"
# The bucket they publish to, when --bucket does not name it: the default of pay-auto's --bucket before
# R2_BUCKET_ID (the archives'). With a publishing account of their own, --bucket or this variable must name it.
PUBLISH_BUCKET_VARIABLE = "RELIQUARY_PAYOUT_PUBLISH_BUCKET"
# What the bucket answers when it refuses the credentials a request was signed with: a session token that
# expired or does not read, a key it does not know, a signature that does not match, a scope that does not
# cover the request. Any 401 or 403 is one too, whatever its code.
CREDENTIALS_REFUSED = frozenset({"AccessDenied", "ExpiredToken", "InvalidAccessKeyId", "InvalidToken",
                                 "SignatureDoesNotMatch", "TokenRefreshRequired", "Unauthorized"})
# The receipts the unattended pass publishes, by their folder in the bucket: its publishing credentials hold
# the index and that folder. A burn's receipt is published by a person, with credentials that hold its own.
PASS_PUBLISHES = ("transfers",)
READ_KEY_VARIABLES = ("R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_SESSION_TOKEN")


@contextlib.contextmanager
def single_pass(journal: Path):
    """One pass at a time on a journal: the journal opened for writing, once, which takes the exclusive lock on
    the file beside it (``Journal``) and holds it until the pass is over and the journal closed. Yields that
    journal, which the command hands to the pass: the lock is taken once per command, never twice in one
    process. Yields None, and holds nothing, when another process has it."""
    from reliquary.ledger.payout import Journal, JournalBusy

    try:
        opened = Journal(journal)
    except JournalBusy:
        yield None
        return
    try:
        yield opened
    finally:
        opened.close()


def _busy(journal: Path) -> typer.Exit:
    typer.echo(f"another pass holds {journal}: nothing was read, signed or sent")
    return typer.Exit(code=EXIT_BUSY)


@ledger_app.callback()
def _ledger() -> None:
    """Payout ledger: miner obligations due at J+1, computed read-only (it pays nothing)."""


def _burn_weekday(value: str) -> int | None:
    """``--burn-day``: the weekday each weekly cycle of moves to the burn account opens (0 Monday ... 6 Sunday),
    or None for ``daily`` (``payout.burn_cycle``)."""
    from reliquary.ledger.payout import BURN_DAYS

    word = value.strip().lower()
    if word == "daily":
        return None
    if word not in BURN_DAYS:
        raise typer.BadParameter(f"--burn-day is a weekday ({', '.join(BURN_DAYS)}) or daily, not {value!r}")
    return BURN_DAYS.index(word)


def _parse_clock(value: str) -> int:
    hours, _, minutes = value.partition(":")
    try:
        seconds = int(hours) * 3600 + int(minutes or 0) * 60
    except ValueError as exc:
        raise typer.BadParameter(f"not a time of day (HH:MM): {value!r}") from exc
    if not 0 <= seconds < 86_400:
        raise typer.BadParameter(f"not a time of day: {value!r}")
    return seconds


def _parse_fallbacks(value: str) -> tuple[str, ...]:
    from reliquary.ledger.obligations import FALLBACKS

    found = tuple(part.strip() for part in (value or "").split(",") if part.strip())
    if any(f not in FALLBACKS for f in found):
        raise typer.BadParameter(f"--fallback takes a list of {', '.join(FALLBACKS)}, got {value!r}")
    return found


def _parse_budgets(values: list[str]) -> dict[str, int]:
    from reliquary.ledger.obligations import RAO_PER_ALPHA

    budgets = {}
    for value in values:
        task, sep, alpha = value.partition("=")
        if not sep or not task:
            raise typer.BadParameter(f"--order-budget takes TASK=ALPHA, got {value!r}")
        try:
            amount = float(alpha)
        except ValueError as exc:
            raise typer.BadParameter(f"--order-budget takes TASK=ALPHA, got {value!r}") from exc
        if not math.isfinite(amount) or amount < 0:
            raise typer.BadParameter(f"an order budget must be a finite alpha amount >= 0, got {alpha!r}")
        budgets[task] = math.floor(amount * RAO_PER_ALPHA)
    return budgets


def _parse_instant(value: str | None) -> float:
    if not value:
        return time.time()
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


@ledger_app.command("report")
def report_command(
    pay_day: str = typer.Option(None, "--pay-day", help="UTC day of the pass (YYYY-MM-DD); default: the last "
                                                        "pass at or before --as-of"),
    as_of: str = typer.Option(None, "--as-of", help="ISO time the ledger is seen at; default: now"),
    archives: str = typer.Option("r2", "--archives", help="'r2' (the bucket, read-only) or a local directory "
                                                          "laid out as reliquary/corpus-periods/"),
    prices: str = typer.Option("registry", "--prices", help="where the frozen ceilings come from: 'registry' "
                                                            "(the bucket), 'api' (pay.price_ceiling) or 'none'"),
    api: str = typer.Option(None, "--api", help="the public order routes (default https://api.reliqua.ai)"),
    pending: bool = typer.Option(True, "--pending/--no-pending", help="list work awaiting audit from the "
                                                                      "public routes"),
    rate: str = typer.Option("frozen", "--rate", help="'frozen' (each order's ceiling), 'chain' (the miners' "
                                                      "alpha per period now), or a number of alpha per period"),
    fallback: str = typer.Option("", "--fallback", help="with --rate frozen: what an archive whose price matches "
                                                        "no ceiling may be valued at (latest,chain), each labelled; "
                                                        "default none: it is unvalued"),
    collector_hotkey: str = typer.Option(None, "--collector-hotkey", help="the collector's hotkey: not a miner, "
                                                                          "left out of the reconciliation"),
    lag_days: int = typer.Option(1, "--lag-days", help="an obligation of work day D is due on the pass of D+lag"),
    pay_at: str = typer.Option("12:00", "--pay-at", help="time of the daily pass, UTC (HH:MM)"),
    hold_hours: float = typer.Option(0.0, "--hold-hours", help="least time from settlement to due"),
    escalate_days: float = typer.Option(7.0, "--escalate-days", help="work awaiting audit longer than this is "
                                                                     "flagged for a manual decision"),
    order_budget: list[str] = typer.Option([], "--order-budget", help="TASK=ALPHA: a budget for a whole order "
                                                                      "(repeatable)"),
    history_days: int = typer.Option(16, "--history-days", help="days of settled shares available for chain reconciliation"),
    chain: bool = typer.Option(True, "--chain/--no-chain", help="reconcile with the chain's miner incentive"),
    network: str = typer.Option("archive", "--network", help="the chain endpoint for historical reads"),
    netuid: int = typer.Option(81, "--netuid"),
    window_days: int = typer.Option(7, "--window-days", help="UTC days reconciled, ending at the pass day"),
    lag_epochs: int = typer.Option(None, "--lag-epochs", help="epochs between a weight-set and the epoch that "
                                                              "pays it; default: the commit-reveal period"),
    tolerance: float = typer.Option(0.01, "--tolerance", help="largest gap per hotkey over the window"),
    min_alpha: float = typer.Option(0.0, "--min-alpha", help="hotkeys scheduled less than this are not checked"),
    out: Path = typer.Option(None, "--out", help="directory for report-<day>.json and obligations-<day>.jsonl"),
    as_json: bool = typer.Option(False, "--json", help="print the whole report as JSON"),
    overflow_dir: Path = typer.Option(None, "--overflow-dir", help="with --chain and the fixed share on: the "
                                                                  "designated validator's weight-overflow/ lists; "
                                                                  "the clamp's cut is credited from them "
                                                                  "(without them it is not modelled)"),
) -> None:
    """Build the obligations and the report of one pass. Read-only."""
    from reliquary.ledger.obligations import PayTerms, pass_day
    from reliquary.ledger.report import obligation_rows, render_text
    from reliquary.ledger.sources import DEFAULT_API

    now = _parse_instant(as_of)
    terms = PayTerms(lag_days=lag_days, pay_at_seconds=_parse_clock(pay_at), hold_seconds=hold_hours * 3600,
                     escalate_after_seconds=escalate_days * 86_400)
    day = date.fromisoformat(pay_day) if pay_day else pass_day(now, terms)
    if rate not in ("frozen", "chain"):
        try:
            fixed = float(rate)
        except ValueError as exc:
            raise typer.BadParameter(f"--rate is 'frozen', 'chain' or a number, got {rate!r}") from exc
    else:
        fixed = None
    if prices not in ("registry", "api", "none"):
        raise typer.BadParameter(f"--prices is 'registry', 'api' or 'none', got {prices!r}")
    first_seen_path = None if out is None else out / FIRST_SEEN_FILE
    first_seen = _load_first_seen(first_seen_path)
    report, ledger = asyncio.run(collect_report(
        now=now, pay_day=day, terms=terms, archives=archives, prices=prices, api=api or DEFAULT_API,
        pending=pending, rate=rate, fixed_rate=fixed, budgets=_parse_budgets(order_budget),
        fallbacks=_parse_fallbacks(fallback), collector_hotkey=collector_hotkey,
        history_days=history_days, chain=chain, network=network, netuid=netuid, window_days=window_days,
        lag_epochs=lag_epochs, tolerance=tolerance, min_alpha=min_alpha, first_seen=first_seen,
        overflow_dir=overflow_dir))
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / f"report-{day.isoformat()}.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
        with (out / f"obligations-{day.isoformat()}.jsonl").open("w") as handle:
            for row in obligation_rows(ledger.obligations, now):
                handle.write(json.dumps(row, sort_keys=True) + "\n")
        first_seen_path.write_text(json.dumps(first_seen, indent=1, sort_keys=True) + "\n")
    typer.echo(json.dumps(report, indent=1, sort_keys=True) if as_json else render_text(report))


async def collect_report(*, now: float, pay_day: date, terms, archives: str, prices: str, api: str,
                         pending: bool, rate: str, fixed_rate: float | None, budgets: dict[str, int],
                         history_days: int, chain: bool, network: str, netuid: int, window_days: int,
                         lag_epochs: int | None, tolerance: float, min_alpha: float,
                         first_seen: dict[str, float], fallbacks: tuple[str, ...] = (),
                         collector_hotkey: str | None = None, overflow_dir: Path | None = None):
    """Read every input (read-only) and assemble the report; returns (report, ledger)."""
    from reliquary.ledger import sources
    from reliquary.ledger.obligations import (
        RATE_CHAIN,
        RATE_FIXED,
        RATE_FROZEN,
        RatePolicy,
        build_ledger,
        day_start,
        pending_from_archives,
    )
    from reliquary.ledger.reconcile import reconcile
    from reliquary.ledger.report import contract_debt_summary, daily_report
    from reliquary.validator import corpus_periods as cp

    first_work = cp.period_of(day_start(pay_day - timedelta(days=history_days)))
    source = sources.BucketArchives() if archives == "r2" else sources.DirectoryArchives(archives)
    # This read-only ledger has no payment journal. Every earned obligation still belongs
    # in its history, even after its pass; the chain comparison alone has a lookback.
    refs = [ref for ref in await source.refs(work_from=0)
            if ref.settled_at is None or ref.settled_at <= now]
    used = {"archives": archives if archives == "r2" else "directory", "archives_read": len(refs),
            "first_work_period": 0, "history_days": history_days, "prices": prices,
            "reconciliation_first_entry": first_work, "full_history_tasks": sorted({ref.task_id for ref in refs})}

    ceilings, pay_ceilings, floored, collector_tasks, rails, registered, retired = {}, {}, [], [], {}, (), ()
    pending_items, pricing = [], {}
    if pending:
        settled = {(ref.task_id, ref.work_period) for ref in refs}
        pending_items, pricing = await asyncio.to_thread(
            sources.api_pending, api, now=now, settled=settled, first_seen=first_seen)
        # The public status gives no time for unaudited work: its age counts from the first
        # report that saw it (kept under --out), and is forgotten once it is audited.
        awaiting = {item.job_id for item in pending_items if item.reason == "awaiting_audit"}
        for job_id in set(first_seen) - awaiting:
            del first_seen[job_id]
        for job_id in awaiting:
            first_seen.setdefault(job_id, now)
        pending_items = [_with_first_seen(item, first_seen) for item in pending_items]
        used["pending"] = api
    pending_items += pending_from_archives(refs, now)
    if prices == "registry":
        view = await sources.read_registry_ceilings()
        ceilings, pay_ceilings, floored = view.ceilings, view.pay_ceilings, view.floored
        rails, registered, retired = dict(view.collector_from), view.contract_tasks, view.retired_tasks
        # Paid by the collector, not by the weights: left out of the reconciliation with the chain.
        collector_tasks = list(view.collector_tasks)
        used["collector_tasks"] = collector_tasks
    elif prices == "api":
        jobs = {str(ref.document.get("job_id") or ref.task_id): ref.task_id for ref in refs}
        by_job = await asyncio.to_thread(sources.api_ceilings, api, list(jobs), pricing=pricing)
        ceilings = {jobs[job]: found for job, found in by_job.items()}

    subtensor = None
    chain_rate = None
    try:
        if chain or rate == "chain":
            subtensor = await _subtensor(network)
            chain_rate = await sources.chain_alpha_per_period(subtensor, netuid)
            used["chain_alpha_per_period"] = chain_rate
        if fixed_rate is not None:
            policy = RatePolicy(mode=RATE_FIXED, alpha_per_period=fixed_rate)
        elif rate == "chain":
            policy = RatePolicy(mode=RATE_CHAIN, alpha_per_period=chain_rate)
        else:
            if "chain" in fallbacks and chain_rate is None:
                raise typer.BadParameter("--fallback chain needs the chain (drop --no-chain)")
            policy = RatePolicy(mode=RATE_FROZEN, alpha_per_period=chain_rate, fallbacks=fallbacks)
        contract_tasks = sources.contract_tasks_of(refs, registered)
        closings = await source.closings(contract_tasks, as_of=now)
        ledger = build_ledger(refs, ceilings=ceilings, rates=policy, terms=terms, pay_ceilings=pay_ceilings,
                              order_budgets_rao=budgets, closings=closings.found, rails=rails,
                              contracts=contract_tasks, unreadable=closings.unreadable)
        reconciliation = None
        if chain:
            end = day_start(pay_day)
            start = day_start(pay_day - timedelta(days=window_days))
            epochs, meta = await sources.read_epoch_pays(
                subtensor, netuid, start=start, end=end,
                progress=lambda count, block: typer.echo(f"chain: {count} epochs read, back to block {block}",
                                                         err=True))
            used["chain"] = {"network": network, "netuid": netuid, **meta}
            lag = lag_epochs if lag_epochs is not None else (
                meta["commit_reveal_period"] if meta["commit_reveal"] else 0)
            fixed_shares, activation, cuts, fixed_note = await fixed_share_terms(
                refs, start=start, end=end, overflow_dir=overflow_dir)
            recent_shares = (row for shares in (ledger.shares, fixed_shares) for row in shares
                             if row[1] >= first_work)
            reconciliation = reconcile(recent_shares, epochs, start=start, end=end,
                                       lag_epochs=lag, tolerance=tolerance, min_alpha=min_alpha,
                                       earliest_entry=first_work, exclude_tasks=collector_tasks,
                                       exclude_hotkeys=[collector_hotkey] if collector_hotkey else [],
                                       fixed_share_from_block=activation, cuts=cuts,
                                       epoch_blocks=int(meta.get("tempo", 360)) + 1)
            reconciliation["fixed_share"] = fixed_note
    finally:
        if subtensor is not None:
            from reliquary.infrastructure.chain import close_subtensor

            await close_subtensor(subtensor)
    report = daily_report(ledger, now=now, pay_day=pay_day, terms=terms, rates=policy, pending=pending_items,
                          reconciliation=reconciliation, sources=used, floored_tasks=floored,
                          collector_tasks=collector_tasks)
    if debts := contract_debt_summary(refs):
        report["contract_debts"] = debts
    # Contract orders whose pay is held whole until a valid closing is read, and why; among them, retired ones
    # with no closing yet, and closings that cannot be parsed.
    report["contract_holds"] = dict(ledger.contract_holds)
    report["contract_closing_late"] = list(sources.closing_late(contract_tasks, retired=retired, read=closings))
    report["contract_closing_unreadable"] = list(closings.unreadable)
    return report, ledger


class _RefArchives:
    """The report's archives, as the weight setter's split reads period archives (``R2PeriodArchives``)."""

    def __init__(self, refs) -> None:
        self._docs = {(ref.task_id, ref.work_period, ref.entry_period): ref.document for ref in refs}

    async def list(self, task_id):
        return sorted((work, entry) for task, work, entry in self._docs if task == task_id)

    async def read(self, task_id, work, entry):
        return self._docs.get((task_id, work, entry))


async def fixed_share_terms(refs, *, start: float, end: float, overflow_dir: Path | None = None,
                            declared=None, activation: int | None = None,
                            share: float | None = None):
    """The fixed share for the reconciliation: (its shares, its activation block, the clamp's cuts, a note).

    The split is the weight setter's own (``WeightOnlyValidator._fixed_share_split``) over the report's archives,
    for every entry period the window's weight-sets replay. The cuts come from ``overflow_dir`` (the designated
    validator's lists, ``reconcile.load_overflow``); without it the clamp is left out, and the note says so.
    Defaults: the registry and ``constants.FIXED_SHARE`` / ``FIXED_SHARE_ACTIVATION_BLOCK``."""
    from reliquary import constants
    from reliquary.ledger.reconcile import MAX_LAG_FIT, fixed_share_shares, load_overflow
    from reliquary.validator import corpus_periods as cp
    from reliquary.validator.weight_only import WeightOnlyValidator

    activation = constants.FIXED_SHARE_ACTIVATION_BLOCK if activation is None else activation
    share = constants.FIXED_SHARE if share is None else share
    if activation is None:
        return [], None, None, {"activation_block": None, "note": "off (no activation block): not paid"}
    if declared is None:
        from reliquary.infrastructure.task_registry_store import read_registry

        declared, _ = await read_registry(strict=False)
    current = cp.period_of(end)
    depth = current - cp.period_of(start) + MAX_LAG_FIT + 1 + cp.REPLAY_DEPTH
    split = await WeightOnlyValidator._fixed_share_split(declared, share=share, archives=_RefArchives(refs), now=end,
                                                         genesis=cp.PERIOD_EPOCH, depth=depth)
    note = {"activation_block": activation, "share": share, "entry_periods": len(split)}
    if overflow_dir is None:
        return fixed_share_shares(split), activation, None, {
            **note, "overflow": None,
            "note": (f"{share:.0%} from block {activation}, {len(split)} entry periods; the clamp to "
                     f"{1 - share:.0%} is NOT modelled (no --overflow-dir): a hotkey it cut shows a gap")}
    cuts, read = load_overflow(overflow_dir)
    return fixed_share_shares(split), activation, cuts, {
        **note, "overflow": read,
        "note": (f"{share:.0%} from block {activation}, {len(split)} entry periods; the clamp's cut credited "
                 f"from {read['lists']} list(s) and {read['markers']} marker(s) in {overflow_dir}")}


@ledger_app.command("pay")
def pay_command(
    collector_coldkey: str = typer.Option(..., "--collector-coldkey", help="the collector's coldkey (SS58), "
                                                                           "which holds the stake paid out"),
    collector_hotkey: str = typer.Option(..., "--collector-hotkey", help="the collector's hotkey (SS58): the "
                                                                         "stake moves on it"),
    journal: Path = typer.Option(DEFAULT_JOURNAL, "--journal", help="the payer's one journal (SQLite); keep it, "
                                                                    "and back it up: it is what was paid"),
    receipts: Path = typer.Option(DEFAULT_RECEIPTS, "--receipts", help="directory each pass's receipt is written to; "
                                                                       "a pass stops while one of them lists a paid "
                                                                       "batch the published index does not"),
    bucket: str = typer.Option(None, "--bucket", help="the bucket receipts are published to: the pass reads the "
                                                      "published index there (default: R2_BUCKET_ID)"),
    pay_day: str = typer.Option(None, "--pay-day", help="dry run only: UTC day of the pass; default: the last "
                                                        "pass at or before now"),
    as_of: str = typer.Option(None, "--as-of", help="dry run only: ISO time the pass is seen at; default: now"),
    archives: str = typer.Option("r2", "--archives", help="'r2' (read-only; the only source an execution reads) "
                                                          "or, for a dry run, a local directory"),
    prices: str = typer.Option("registry", "--prices", help="'registry' (needed to execute), 'api' or 'none'"),
    api: str = typer.Option(None, "--api", help="the public order routes, for --prices api"),
    lag_days: int = typer.Option(1, "--lag-days", help="dry run only, other than 1"),
    pay_at: str = typer.Option("12:00", "--pay-at", help="time of the daily pass, UTC (HH:MM); dry run only, other "
                                                         "than 12:00"),
    hold_hours: float = typer.Option(0.0, "--hold-hours", help="dry run only, other than 0"),
    history_days: int = typer.Option(16, "--history-days", help="work days of native tasks read back (counted, "
                                                                "never paid); collector-rail tasks are read whole"),
    network: str = typer.Option("archive", "--network", help="the chain endpoint (an archive node: owners "
                                                             "are read at the blocks obligations were earned in)"),
    netuid: int = typer.Option(81, "--netuid"),
    min_transfer: float = typer.Option(None, "--min-transfer", help="alpha a destination must be owed in all to "
                                                                    "be paid; default: the chain's minimum stake "
                                                                    "(DefaultMinStake, 0.002 TAO) in alpha at the "
                                                                    "subnet price, +25 %. Never below the chain's "
                                                                    "transfer minimum (DefaultMinTransfer, 0.0001 TAO) "
                                                                    "at that price"),
    batch_size: int = typer.Option(16, "--batch-size", help="transfers per batch_all, at most 28 (runtime spec 497); "
                                                            "a batch is also cut to the runtime's per-extrinsic "
                                                            "weight"),
    reserve: float = typer.Option(0.0, "--reserve", help="alpha of the collector's stake never paid out"),
    era_period: int = typer.Option(64, "--era-period", help="blocks a signed batch stays valid (power of two)"),
    assume_collector: list[str] = typer.Option([], "--assume-collector", help="dry run only: plan TASK as if it "
                                                                             "were on the collector rail"),
    execute: bool = typer.Option(False, "--execute", help="sign and send (default: a dry run that signs "
                                                          "nothing and writes only its receipt)"),
    confirm_rao: int = typer.Option(None, "--confirm-rao", help="with --execute: the pass's total in rao, as the "
                                                                "dry run printed it; any other total sends nothing"),
    confirm_plan: str = typer.Option(None, "--confirm-plan", help="with --execute: the plan digest the dry run "
                                                                  "printed; any other plan sends nothing"),
    payer: str = typer.Option(None, "--payer", help="the account that signs when it is not the collector's "
                                                    "coldkey (SS58): one that holds a Transfer proxy on it, and "
                                                    "no other. Default: the collector's coldkey signs"),
    payer_delay: int = typer.Option(0, "--payer-delay", help="with --payer: the least delay, in blocks, its proxy "
                                                             "must have. 0: a proxy with no delay pays each batch "
                                                             "at once. Above 0 (7200 is 24 h): each batch is "
                                                             "announced, then executed by a later pass once the "
                                                             "delay has passed"),
    announce_lead_hours: float = typer.Option(None, "--announce-lead-hours",
                                              help="with --payer-delay: announce what will be due within this "
                                                   "many hours, so that it lands when due rather than a delay "
                                                   "later. Default: the approved terms' (0); dry run only, "
                                                   "other than the default"),
    wallet_name: str = typer.Option(None, "--wallet-name", help="with --execute: the wallet that signs (the "
                                                                "collector's, or with --payer the payer's)"),
    wallet_path: str = typer.Option(None, "--wallet-path", help="with --execute: where the wallet lives"),
    signing_service: bool = typer.Option(False, "--signing-service",
                                         help="with --execute, --payer and --payer-delay: the payer's key is in "
                                              "the payout signing service (RELIQUARY_PAYOUT_SIGNER_URL, _CA, _CERT, _KEY), "
                                              "not in a wallet here. It signs announced batches only, within "
                                              "its own ceilings"),
    wait_seconds: float = typer.Option(600.0, "--wait-seconds", help="how long to wait for a batch to be final"),
) -> None:
    """Pay the obligations due at a pass from the collector's stake (transfer_stake), each once.

    A dry run by default: it plans, settles nothing, signs nothing, and writes only its receipt.

    With --payer, the batches are signed by that account as a proxy of the collector's coldkey (Proxy.proxy,
    type Transfer): the coldkey can stay offline. The stake still leaves the collector's coldkey; the fee and
    the nonce are the payer's.

    With --payer-delay, the payer's proxy has a delay: a pass announces each batch (Proxy.announce of its hash),
    and a later pass, once the delay has passed, executes it (Proxy.proxy_announced). In between, the
    collector's coldkey can reject it, and reliquary ledger withdraw has the payer remove it. The next day's
    pass executes it: it waits, up to --wait-seconds, for the last blocks of the delay, and needs no
    confirmation, the plan was confirmed when it was announced. From 10 % of the unpaid share routed to the
    collector on, only a payer with a delay of 7200 blocks or more pays.

    Only tasks on the collector rail (payout_rail: collector in the registry) are ever paid, from the rail's
    first work period on, at their frozen rate. An execution pays at the approved terms only, at the clock's
    time, from the bucket's archives, only once the journal is initialised (journal-init), and only once every
    earlier executed receipt that paid is published (publish --execute)."""
    from reliquary.ledger.obligations import RAO_PER_ALPHA, PayTerms, pass_day

    if prices not in ("registry", "api", "none"):
        raise typer.BadParameter(f"--prices is 'registry', 'api' or 'none', got {prices!r}")
    if confirm_rao is not None and not execute:
        raise typer.BadParameter("--confirm-rao goes with --execute")
    if confirm_plan is not None and not execute:
        raise typer.BadParameter("--confirm-plan goes with --execute")
    approved_lead = APPROVED_TERMS["announce_lead_hours"] if payer_delay else 0.0
    if announce_lead_hours is None:
        announce_lead_hours = approved_lead
    if execute:
        # What an execution pays is pinned: what a dry run may vary to preview, it may not.
        if prices != "registry":
            raise typer.BadParameter("--execute pays only tasks the registry puts on the collector rail: "
                                     "use --prices registry")
        if archives != "r2":
            raise typer.BadParameter("--execute reads the bucket's archives (--archives r2), not a copy")
        if as_of or pay_day:
            raise typer.BadParameter("--execute pays as of now: --as-of and --pay-day are for a dry run")
        if (lag_days, pay_at, hold_hours, announce_lead_hours) != (
                APPROVED_TERMS["lag_days"], APPROVED_TERMS["pay_at"], APPROVED_TERMS["hold_hours"], approved_lead):
            raise typer.BadParameter("--execute pays at the approved terms (J+1 at 12:00 UTC, no hold, nothing "
                                     "announced before it is due): --lag-days, --pay-at, --hold-hours and "
                                     "--announce-lead-hours are for a dry run")
        if assume_collector:
            raise typer.BadParameter("--assume-collector is for a dry run only")
        if signing_service and (payer is None or payer_delay <= 0 or wallet_name):
            raise typer.BadParameter("--signing-service signs for a payer with a delay (--payer and --payer-delay), "
                                     "and replaces --wallet-name")
        if not wallet_name and not signing_service:
            raise typer.BadParameter("--execute needs --wallet-name (the collector's coldkey signs, or with "
                                     "--payer the payer's), or --signing-service")
    elif signing_service:
        raise typer.BadParameter("--signing-service goes with --execute")
    if payer is not None and payer in (collector_coldkey, collector_hotkey):
        raise typer.BadParameter("--payer is an account other than the collector's: leave it out when the "
                                 "collector's coldkey signs")
    if payer_delay < 0 or (payer_delay and payer is None):
        raise typer.BadParameter("--payer-delay is the delay, in blocks, of the proxy --payer signs through")
    if not math.isfinite(announce_lead_hours) or announce_lead_hours < 0 or (announce_lead_hours
                                                                            and not payer_delay):
        raise typer.BadParameter("--announce-lead-hours is a number of hours >= 0, with --payer-delay")
    now = _parse_instant(as_of)
    terms = PayTerms(lag_days=lag_days, pay_at_seconds=_parse_clock(pay_at), hold_seconds=hold_hours * 3600)
    day = date.fromisoformat(pay_day) if pay_day else pass_day(now, terms)
    from reliquary.ledger.payout import MAX_BATCH_SIZE

    if not 1 <= batch_size <= MAX_BATCH_SIZE:
        raise typer.BadParameter(f"--batch-size is from 1 to {MAX_BATCH_SIZE}: a batch_all of more transfer_stake "
                                 f"calls exceeds the runtime's per-extrinsic weight (spec 497)")
    for name, value in (("--min-transfer", min_transfer), ("--reserve", reserve)):
        if value is not None and (not math.isfinite(value) or value < 0):
            raise typer.BadParameter(f"{name} must be a finite alpha amount >= 0")
    # An execution is the journal's one writer for as long as it runs: a person's pass and the timer's
    # never overlap. The journal opened for it is the one the pass writes. A dry run writes nothing and takes
    # no lock: it reads a copy of the journal.
    with single_pass(journal.expanduser()) if execute else contextlib.nullcontext() as held:
        if execute and held is None:
            raise _busy(journal.expanduser())
        receipt, path = asyncio.run(collect_payout(
            now=now, as_of_supplied=bool(as_of), pay_day=day, terms=terms, archives=archives, prices=prices, api=api,
            history_days=history_days, network=network, netuid=netuid,
            collector_coldkey=collector_coldkey, collector_hotkey=collector_hotkey, payer=payer,
            payer_delay=payer_delay, announce_lead_seconds=announce_lead_hours * 3600,
            journal_path=journal.expanduser(), receipts=receipts.expanduser(), batch_size=batch_size,
            era_period=era_period, confirm_rao=confirm_rao, confirm_plan=confirm_plan,
            reserve_rao=math.floor(reserve * RAO_PER_ALPHA),
            min_transfer_rao=None if min_transfer is None else math.floor(min_transfer * RAO_PER_ALPHA),
            assume_collector=assume_collector, execute=execute, wallet_name=wallet_name, wallet_path=wallet_path,
            wait_seconds=wait_seconds, signing_service=signing_service, bucket=bucket, journal=held))
    typer.echo(render_payout(receipt))
    typer.echo(f"receipt: {path}")
    if receipt.get("stopped"):
        raise typer.Exit(code=EXIT_STOPPED)


@ledger_app.command("pay-auto")
def pay_auto_command(
    collector_coldkey: str = typer.Option(..., "--collector-coldkey", help="the collector's coldkey (SS58), "
                                                                           "which holds the stake paid out"),
    collector_hotkey: str = typer.Option(..., "--collector-hotkey", help="the collector's hotkey (SS58): the "
                                                                         "stake moves on it"),
    payer: str = typer.Option(..., "--payer", help="the payer (SS58): its key is in the payout signing service, "
                                                   "and it holds a Transfer proxy with a delay of 7200 blocks "
                                                   "on the collector's coldkey, and no other"),
    max_announce: float = typer.Option(..., "--max-announce", help="alpha a pass announces with no person: a "
                                                                   "larger plan stops the pass and announces "
                                                                   "nothing. Set it close to what a day pays; "
                                                                   "the signing service holds the day's ceiling"),
    journal: Path = typer.Option(DEFAULT_JOURNAL, "--journal", help="the payer's one journal (SQLite)"),
    receipts: Path = typer.Option(DEFAULT_RECEIPTS, "--receipts", help="directory each pass's receipt is written to"),
    history_days: int = typer.Option(16, "--history-days", help="work days of native tasks read back"),
    network: str = typer.Option("archive", "--network", help="the chain endpoint (an archive node)"),
    netuid: int = typer.Option(81, "--netuid"),
    min_transfer: float = typer.Option(None, "--min-transfer", help="as for reliquary ledger pay"),
    batch_size: int = typer.Option(16, "--batch-size", help="transfers per batch_all, at most 28"),
    reserve: float = typer.Option(0.0, "--reserve", help="alpha of the collector's stake never paid out"),
    era_period: int = typer.Option(64, "--era-period", help="blocks a signed batch stays valid (power of two)"),
    wait_seconds: float = typer.Option(600.0, "--wait-seconds", help="how long to wait for a batch to be final"),
    publish: bool = typer.Option(True, "--publish/--no-publish",
                                 help="publish the receipts before and after the pass, with the credentials in "
                                      f"{PUBLISH_KEY_VARIABLES[0]} and {PUBLISH_KEY_VARIABLES[1]} (and their "
                                      f"session token in {PUBLISH_TOKEN_VARIABLE} when they are temporary). With "
                                      "--no-publish, reliquary ledger publish --execute runs after each pass: "
                                      "a pass stops while an earlier paid batch is not published"),
    bucket: str = typer.Option(None, "--bucket", help="the bucket receipts are published to, and where the pass "
                                                      f"reads the published index (default: {PUBLISH_BUCKET_VARIABLE}, "
                                                      "else R2_BUCKET_ID; with "
                                                      f"{PUBLISH_ACCOUNT_VARIABLE}, one of the two must name it)"),
    burn: bool = typer.Option(False, "--burn/--no-burn",
                              help="once the payments are announced, announce the move of the collector's surplus to "
                                   "the burn account this release pins (the burner on the signing host burns it). Off "
                                   "by default; refused while no burn account is pinned"),
    max_burn: float = typer.Option(None, "--max-burn", help="alpha one pass moves to the burn account at most: the "
                                                            "owner's figure, required with --burn. The signing "
                                                            "service's ceilings bound it again"),
    burn_day: str = typer.Option("monday", "--burn-day", help="the weekday each weekly cycle of moves to the burn "
                                                              "account opens, 00:00 UTC: the owner's Monday by "
                                                              "default; daily, one cycle a day, only on the owner's "
                                                              "word naming it"),
) -> None:
    """The daily pass with no person: what a timer runs.

    It is reliquary ledger pay --execute for a payer with a delay whose key is in the payout signing service,
    at the approved terms, with one difference: no person confirms the plan. A plan of at most --max-announce
    is announced under that rule, and the receipt says so; a larger one stops the pass. An announced batch is
    executed by the pass that finds it past its delay, as always.

    It never pays at once, never signs with a wallet on this machine, and never burns. What it announces
    stands on the chain for 7200 blocks before it can be executed: the collector's coldkey can reject it.

    With --burn, once its payments are announced, it announces one more batch: one transfer of the collector's
    surplus (its stake beyond everything in flight, what the collector-rail tasks keep and the reserve) to the
    burn account, at most --max-burn and what the signing service's ceilings leave, once a week from --burn-day
    (the rest the next pass when those ceilings cut it short).
    A later pass executes it only while that surplus is still there, and removes its announcement otherwise; a
    pass without --burn removes it too. Burning is the burner's, on the signing host
    (docs/runbooks/collector-payouts.md, "Automatic burn").

    An announced batch is executed only when the published index shows its announcement listed within 600
    blocks of the block it landed in, read in the bucket the receipts are published to. One that no receipt
    lists yet (the pass that announced it stopped before its receipt was written) gets a receipt rebuilt from
    the journal, published before the pass, while it is that young. Past those blocks its transfers are not
    published while it stands: the pass removes its announcement, and its obligations are announced again
    once the removal is final.

    The identity it reads the bucket with is the environment's, whole: a key without its secret, or a session
    token without both, is refused before the pass does anything.

    The publishing credentials are sent to the storage account RELIQUARY_PAYOUT_PUBLISH_ACCOUNT_ID names when it
    is set (the receipts' bucket in another account than the archives'), and to R2_ACCOUNT_ID's otherwise. The
    registry and the archives are always read in R2_ACCOUNT_ID's. The bucket it publishes to is --bucket, else
    RELIQUARY_PAYOUT_PUBLISH_BUCKET, else R2_BUCKET_ID; with a publishing account set, --bucket or that variable
    must name it, and the pass is refused before it asks anything when neither does.

    A pass that publishes first reads the public index with its publishing credentials, in the bucket it
    publishes to, also when no receipt waits. Credentials the bucket refuses there (a session token that
    expired), or an index that does not read as one, end the pass before it sends anything; credentials
    refused later end it once it has published what it could. No other credentials are tried. It publishes
    the transfers' receipts only: a burn's receipt is left to the credentials that hold its folder.

    One pass runs at a time on a journal. Exit status: 0, nothing to look at; 3, the pass stopped and a
    person must read its receipt; 4, another pass was running and this one did nothing; 1, an error."""
    from reliquary.ledger.obligations import RAO_PER_ALPHA, PayTerms, pass_day
    from reliquary.ledger.payout import MAX_BATCH_SIZE, PAYER_DELAY_BLOCKS

    if payer in (collector_coldkey, collector_hotkey):
        raise typer.BadParameter("--payer is an account other than the collector's")
    if not math.isfinite(max_announce) or max_announce < 0:
        raise typer.BadParameter("--max-announce must be a finite alpha amount >= 0")
    if not 1 <= batch_size <= MAX_BATCH_SIZE:
        raise typer.BadParameter(f"--batch-size is from 1 to {MAX_BATCH_SIZE}")
    for name, value in (("--min-transfer", min_transfer), ("--reserve", reserve)):
        if value is not None and (not math.isfinite(value) or value < 0):
            raise typer.BadParameter(f"{name} must be a finite alpha amount >= 0")
    burn_max_rao, burn_weekday = None, 0
    if burn:
        from reliquary.constants import PAYOUT_BURN_COLDKEY

        if PAYOUT_BURN_COLDKEY is None:
            raise typer.BadParameter("--burn: this release pins no burn account (reliquary/payout_burn_account.py)")
        if max_burn is None or not math.isfinite(max_burn) or max_burn <= 0:
            raise typer.BadParameter("--burn needs --max-burn, a finite alpha amount > 0")
        burn_weekday = _burn_weekday(burn_day)
        burn_max_rao = math.floor(max_burn * RAO_PER_ALPHA)
    elif max_burn is not None:
        raise typer.BadParameter("--max-burn goes with --burn")
    credentials = _publish_credentials() if publish else None
    bucket = _publish_bucket(bucket, credentials)
    _reading_identity()
    journal_path, receipts_dir = journal.expanduser(), receipts.expanduser()
    terms = PayTerms(lag_days=APPROVED_TERMS["lag_days"], pay_at_seconds=_parse_clock(APPROVED_TERMS["pay_at"]),
                     hold_seconds=APPROVED_TERMS["hold_hours"] * 3600)
    summary: dict = {"published": None, "held_receipts": None}
    with single_pass(journal_path) as held:
        if held is None:
            raise _busy(journal_path)
        # First the publishing identity: a pass that could not publish what it announces sends nothing. Then
        # what an earlier pass wrote and did not publish (it died in between): a pass stops while a paid batch
        # is not in the public index.
        if publish:
            _publishing_answers(bucket, credentials)
            summary["published"], _ = _publish_receipts(receipts_dir, bucket, credentials, network=network,
                                                        say_left=True)
        now = time.time()
        refused = None
        try:
            receipt, path = asyncio.run(collect_payout(
                now=now, pay_day=pass_day(now, terms), terms=terms, archives="r2", prices="registry", api=None,
                history_days=history_days, network=network, netuid=netuid, collector_coldkey=collector_coldkey,
                collector_hotkey=collector_hotkey, payer=payer, payer_delay=PAYER_DELAY_BLOCKS,
                announce_lead_seconds=APPROVED_TERMS["announce_lead_hours"] * 3600, journal_path=journal_path,
                receipts=receipts_dir, batch_size=batch_size, era_period=era_period,
                reserve_rao=math.floor(reserve * RAO_PER_ALPHA),
                min_transfer_rao=None if min_transfer is None else math.floor(min_transfer * RAO_PER_ALPHA),
                assume_collector=[], execute=True, wallet_name=None, wallet_path=None, wait_seconds=wait_seconds,
                signing_service=True, auto_confirm_rao=math.floor(max_announce * RAO_PER_ALPHA),
                # The index is read where it is written, with the key that writes it.
                bucket=bucket, publish_with=credentials, journal=held, burn_max_rao=burn_max_rao,
                burn_weekday=burn_weekday))
        except Exception as exc:
            refused = credentials_refused(exc)
            if refused is None:
                _raise_unnamed(exc)
                raise
        finally:
            # Whatever the pass wrote, also a receipt marked incomplete by an error, is published now. What is
            # held then lists an announcement that still stands and was not published in time.
            if publish:
                written, summary["held_receipts"] = _publish_receipts(receipts_dir, bucket, credentials,
                                                                      network=network)
                summary["published"] += written
                _publish_automatic_burns(held.moved_to_burn(), receipts_dir, bucket, credentials, network=network,
                                         netuid=netuid, collector_coldkey=collector_coldkey,
                                         collector_hotkey=collector_hotkey, payer=payer)
    if refused is not None:
        # The pass reads the registry and the archives with the bucket's reading credentials, and the index
        # with the publishing ones: the operation says which request was refused.
        typer.echo(f"pay-auto: the bucket refused the credentials a request of the pass was signed with ({refused}). "
                   f"The registry and the archives are read with {', '.join(READ_KEY_VARIABLES)}; the index with "
                   f"{', '.join((*PUBLISH_KEY_VARIABLES, PUBLISH_TOKEN_VARIABLE))}{_publish_account_said()}. "
                   "Temporary credentials "
                   "expire: issue new ones, of the same scope, and run the pass again. No other credentials "
                   "were tried", err=True)
        raise typer.Exit(code=1)
    typer.echo(render_payout(receipt))
    typer.echo(f"receipt: {path}")
    batches = receipt.get("batches") or []
    rebuilt = receipt.get("announcement_receipts") or {}
    if publish:
        summary["published"] += int(rebuilt.get("published") or 0)
    summary.update({
        # Receipts rebuilt from the journal for announcements no receipt listed: an earlier pass stopped
        # between an announcement's inclusion and its receipt.
        "announcements_rebuilt": list(rebuilt.get("rebuilt") or []),
        "pass_day": receipt["pass_day"], "stopped": receipt.get("stopped"), "confirmed_by": receipt.get("confirmed_by"),
        "planned_rao": (receipt.get("planned") or {}).get("rao"), "plan_digest": receipt.get("plan_digest"),
        "paid_rao": (receipt.get("paid") or {}).get("rao"),
        "batches": {state: sum(1 for b in batches if b.get("state") == state)
                    for state in sorted({str(b.get("state")) for b in batches})},
        # Batches another account executed, which this pass settled from the chain.
        "executed_elsewhere": sorted(str(b.get("batch_id")) for b in receipt.get("recovered") or []
                                     if b.get("executed_by")),
        # Batches removed beside an announcement the journal did not make: each holds its obligations until
        # a person settles it.
        "suspended_batches": sorted(str(b.get("batch_id")) for b in receipt.get("suspended_batches") or []),
        "receipt": str(path)})
    if receipt.get("burn") is not None:
        # With --burn: what this pass moved toward the burn account, or why it moved nothing.
        summary["burn"] = {name: receipt["burn"].get(name) for name in ("planned_rao", "left_rao", "held", "batch_id")}
    # One line a log reader can parse, last.
    typer.echo("pay-auto " + json.dumps(summary, sort_keys=True))
    if receipt.get("stopped"):
        raise typer.Exit(code=EXIT_STOPPED)


def credentials_refused(exc: BaseException) -> str | None:
    """What the bucket answered, when ``exc`` is its refusal of the credentials a request was signed with
    (``CREDENTIALS_REFUSED``, or any 401 or 403): the error's code and the operation. None for anything else.
    The answer's message is left out: it can name the storage account. The code is the bucket's text too, and is
    said as ``plan_check.redact`` says it."""
    from botocore.exceptions import ClientError

    from reliquary.ledger.plan_check import redact

    if not isinstance(exc, ClientError):
        return None
    code = str((exc.response.get("Error") or {}).get("Code") or "")
    status = (exc.response.get("ResponseMetadata") or {}).get("HTTPStatusCode")
    if code not in CREDENTIALS_REFUSED and status not in (401, 403):
        return None
    return redact(f"{code or 'no code'}, HTTP {status}, on {exc.operation_name}")


def _publish_credentials() -> dict:
    """The publishing identity, from variables of its own: a key, its secret and, for temporary
    credentials, their session token. Never the bucket's reading credentials, nor their token."""
    values = [os.environ.get(name, "").strip() for name in PUBLISH_KEY_VARIABLES]
    if not all(values):
        raise typer.BadParameter(f"pay-auto publishes its receipts with credentials of their own: set "
                                 f"{PUBLISH_KEY_VARIABLES[0]} and {PUBLISH_KEY_VARIABLES[1]} (read and write access "
                                 "to the public index and to the transfers' receipts, and nothing else; "
                                 f"{PUBLISH_TOKEN_VARIABLE} too when they are temporary credentials), or pass "
                                 "--no-publish")
    token = os.environ.get(PUBLISH_TOKEN_VARIABLE, "").strip()
    account = os.environ.get(PUBLISH_ACCOUNT_VARIABLE, "").strip()
    if account and not re.fullmatch(r"[0-9a-fA-F]{32}", account):
        raise typer.BadParameter(f"{PUBLISH_ACCOUNT_VARIABLE} names the storage account the receipts are published "
                                 "to: an R2 account id, 32 hexadecimal characters, or unset for R2_ACCOUNT_ID's")
    if account and os.environ.get("R2_ENDPOINT_URL", "").strip():
        # The client's endpoint would replace the account's, and the receipts would go to another account.
        raise typer.BadParameter(f"R2_ENDPOINT_URL names one endpoint for every request, and {PUBLISH_ACCOUNT_VARIABLE} "
                                 "another account for the receipts: unset R2_ENDPOINT_URL, or "
                                 f"{PUBLISH_ACCOUNT_VARIABLE} to publish where R2_ENDPOINT_URL points")
    return {"access_key_id": values[0], "secret_access_key": values[1],
            **({"session_token": token} if token else {}), **({"account_id": account} if account else {})}


def _publish_bucket(given: str | None, credentials: Mapping | None) -> str | None:
    """The bucket the pass publishes to and reads the published index in: ``--bucket``, else
    ``PUBLISH_BUCKET_VARIABLE``; None when neither names one (R2_BUCKET_ID's, as before). Publishing in an account
    of its own (``PUBLISH_ACCOUNT_VARIABLE``), one of them must name it: R2_BUCKET_ID names the archives' bucket,
    in R2_ACCOUNT_ID's account, and is never taken for it. Said before anything is asked, by the variables'
    names, never their values."""
    named = (given or "").strip() or os.environ.get(PUBLISH_BUCKET_VARIABLE, "").strip()
    if named:
        return named
    if credentials is not None and credentials.get("account_id"):
        raise typer.BadParameter(f"{PUBLISH_ACCOUNT_VARIABLE} sends the publishing credentials to a storage account "
                                 "of their own: name the receipts' bucket there, with --bucket or "
                                 f"{PUBLISH_BUCKET_VARIABLE}. R2_BUCKET_ID names the archives' bucket, in "
                                 "R2_ACCOUNT_ID's account, and is not taken for it")
    return None


def _publish_account_said() -> str:
    """Where the publishing credentials were sent, by the variable that names it: never the account itself."""
    if os.environ.get(PUBLISH_ACCOUNT_VARIABLE, "").strip():
        return f", in the storage account {PUBLISH_ACCOUNT_VARIABLE} names"
    return ""


def _raise_unnamed(exc: BaseException) -> None:
    """Raise ``exc`` again without what its text says of the bucket: when it names a storage account (either:
    an endpoint's address names its account), the bucket's endpoint or R2_ENDPOINT_URL's address, and always
    for an index that does not read as one (``NotAnIndex``: its text quotes what the index holds). Its type and
    its text, masked as ``plan_check.redact`` masks what the watch publishes, and not the error it was raised
    from. Nothing otherwise: the caller raises ``exc`` as it is."""
    from reliquary.ledger.plan_check import names_storage, redact
    from reliquary.ledger.receipts import NotAnIndex

    text = str(exc)
    if not isinstance(exc, NotAnIndex) and not names_storage(text):
        return
    raise MaskedError(f"{type(exc).__name__}: {redact(text)}") from None


class MaskedError(RuntimeError):
    """An error raised again without what its text said of the bucket (``_raise_unnamed``)."""


def _reading_identity() -> None:
    """The identity the pass reads the registry and the archives with is the environment's. A part of one (a
    token without its key and its secret, a key without its secret) is said here, before the pass holds its
    journal: no client is built with it."""
    from reliquary.infrastructure.storage import r2_identity

    try:
        r2_identity()
    except ValueError as exc:
        raise typer.BadParameter(f"pay-auto reads the registry and the archives with "
                                 f"{', '.join(READ_KEY_VARIABLES)}: {exc}") from exc


def _publishing_refused(exc: BaseException) -> typer.Exit | None:
    """The exit of a pass whose publishing credentials the bucket refused, said on the way; None when ``exc``
    is anything else, which its caller raises again."""
    refused = credentials_refused(exc)
    if refused is None:
        return None
    typer.echo(f"pay-auto: the bucket refused the publishing credentials ({refused}): "
               f"{', '.join((*PUBLISH_KEY_VARIABLES, PUBLISH_TOKEN_VARIABLE))}."
               + (f" They were sent to the storage account {PUBLISH_ACCOUNT_VARIABLE} names." if _publish_account_said()
                  else "")
               + " Temporary credentials expire: "
               "issue new ones, for the public index and the transfers' receipts alone, and run the pass again. "
               "No other credentials were tried, the bucket's reading ones included", err=True)
    return typer.Exit(code=1)


def _publishing_answers(bucket: str | None, credentials: dict) -> None:
    """Before a pass publishes or asks for a signature, the public index is read in the bucket it publishes
    to, with the publishing credentials, and must read as an index (``receipts.sound_index``), also when
    there is no local receipt to publish. A pass the bucket would refuse to publish for (temporary
    credentials that expired) announces and executes nothing; nor does one whose index cannot be read for
    another reason, or does not read as one. A read does not show that a write is allowed: credentials
    that may only read are refused at the first receipt."""
    from reliquary.ledger.plan_check import redact
    from reliquary.ledger.receipts import INDEX_KEY, NotAnIndex, read_index

    try:
        asyncio.run(read_index(bucket=bucket, **credentials))
    except NotAnIndex as exc:
        # What the index holds is said as the watch says it: no storage account, URL or endpoint.
        typer.echo(f"pay-auto: {INDEX_KEY} in the bucket the pass publishes to does not read as the index of "
                   f"published receipts: {redact(exc.problem)}. Nothing was announced, executed or published. A "
                   "person reads that object before the pass runs again", err=True)
        raise typer.Exit(code=1) from None
    except Exception as exc:
        stop = _publishing_refused(exc)
        if stop is None:
            _raise_unnamed(exc)
            raise
        raise stop from exc


def _publish_receipts(receipts: Path, bucket: str | None, credentials: dict, *, network: str,
                      say_left: bool = False) -> tuple[int, list]:
    """Publish every transfers' receipt of ``receipts`` not yet in the bucket, the chain read first for each
    that shows an announced call, and again once it and its line are public; returns (how many were written,
    the file names held). A receipt of another kind (a burn's) is left, with no request to the bucket: the
    pass's credentials do not hold its folder. ``say_left``: name each one left."""
    from reliquary.ledger.receipts import publish

    try:
        results = asyncio.run(publish(sorted(receipts.glob("*.json")), execute=True, bucket=bucket,
                                      view=_standing_view(network), kinds=PASS_PUBLISHES, **credentials))
    except Exception as exc:
        stop = _publishing_refused(exc)
        if stop is None:
            _raise_unnamed(exc)
            raise
        raise stop from exc
    for result in results if say_left else ():
        if result["action"] == "left":
            typer.echo(f"pay-auto: {Path(result['path']).name} is a receipt under {result['kind']}/, which the pass "
                       "does not publish: publish it with `reliquary ledger publish --execute` and credentials "
                       "that hold that folder", err=True)
    return (sum(1 for result in results if result["action"] == "written"),
            sorted(Path(result["path"]).name for result in results if result["action"] == "held"))


def _publish_automatic_burns(moves: list[dict], receipts: Path, bucket: str | None, credentials: dict, *,
                             network: str, netuid: int, collector_coldkey: str, collector_hotkey: str,
                             payer: str) -> None:
    from reliquary.constants import PAYOUT_BURN_COLDKEY

    if not moves or PAYOUT_BURN_COLDKEY is None:
        return
    from reliquary.infrastructure.chain import close_subtensor
    from reliquary.ledger.burn_receipts import publish_burn_receipts
    from reliquary.signer.payout_burn import BurnConfig

    async def run():
        config = BurnConfig(netuid=netuid, collector_coldkey=collector_coldkey, collector_hotkey=collector_hotkey,
                            account=PAYOUT_BURN_COLDKEY, network=network, key_file="", state_dir="", payer=payer)
        subtensor = await _subtensor(network)
        try:
            await publish_burn_receipts(moves, receipts, subtensor, config, bucket=bucket, credentials=credentials)
        finally:
            await close_subtensor(subtensor)

    try:
        asyncio.run(asyncio.wait_for(run(), timeout=45.0))
    except Exception as exc:  # noqa: BLE001 - a later pass retries publication without delaying payments
        typer.echo(f"pay-auto: burn receipt publication will retry ({type(exc).__name__})", err=True)


def _standing_view(network: str):
    """What ``receipts.publish`` asks of the chain (``receipts.StandingView``), read on ``network`` each
    time it is asked (before a receipt that shows an announced call is written, and again for the proof of
    its line): the finalized head, and the announcements the receipt's payer holds there."""

    async def view(receipt: Mapping):
        from reliquary.infrastructure.chain import close_subtensor

        payer, collector = receipt.get("payer"), receipt.get("collector_coldkey")
        if not payer or not collector:
            raise ValueError("the receipt names no payer or no collector")
        subtensor = await _subtensor(network)
        try:
            chain = _payout_chain(subtensor, netuid=int(receipt.get("netuid") or 0), collector_coldkey=str(collector),
                                  collector_hotkey=str(receipt.get("collector_hotkey") or ""), payer=str(payer))
            head = await chain.finalized_block()
            return head, await chain.payer_announcements(head)
        finally:
            await close_subtensor(subtensor)

    return view


def _standing_from(chain, config):
    """``_standing_view`` from a pass's own reader of the chain: for that pass's payer and collector only."""

    async def view(receipt: Mapping):
        if receipt.get("payer") != config.payer or receipt.get("collector_coldkey") != config.collector_coldkey:
            raise ValueError("the receipt is another payer's or another collector's")
        head = await chain.finalized_block()
        return head, await chain.payer_announcements(head)

    return view


async def collect_payout(*, now: float, pay_day: date, terms, archives: str, prices: str, api: str | None,
                         history_days: int, network: str, netuid: int, collector_coldkey: str, collector_hotkey: str,
                         journal_path: Path, receipts: Path, batch_size: int, era_period: int, reserve_rao: int,
                         min_transfer_rao: int | None, assume_collector: list[str], execute: bool,
                         wallet_name: str | None, wallet_path: str | None, wait_seconds: float,
                         confirm_rao: int | None = None, confirm_plan: str | None = None,
                         as_of_supplied: bool = False, payer: str | None = None, payer_delay: int = 0,
                         announce_lead_seconds: float = 0.0, signing_service: bool = False,
                         auto_confirm_rao: int | None = None, bucket: str | None = None,
                         publish_with: Mapping | None = None, journal=None, burn_max_rao: int | None = None,
                         burn_weekday: int | None = 0):
    """Build the ledger (read-only), then run one pass; returns (receipt, receipt path).

    ``burn_max_rao``: the pass moves the collector's surplus to the burn account, at most this much
    (``pay-auto --burn``); what the collector-rail tasks keep is read for it first (``surplus_inputs``). None: it
    moves nothing there, and removes the announcement of a move that stands.

    ``journal``: the journal the command opened for writing, whose lock it holds (``single_pass``): the pass
    writes that one, and the command closes it. None: the pass opens its own, read-only for a dry run, and
    closes it.

    Collector-rail tasks are read whole (what is still owed never leaves view); other tasks over the last
    ``history_days`` only, to count what the weights pay. Obligations are valued at the frozen rate only.

    ``bucket``: the bucket the receipts are published to; the published index is read there (default: the
    bucket of the archives). ``publish_with``: the publishing credentials, when this pass publishes: the
    index is read with them, and a receipt rebuilt for a standing announcement is published before the pass.

    For a payer with a delay, the announcement watch's last observation is read on GitHub just before the
    pass, with no token: the pass announces only under a recent one that names its collector and payer."""
    if journal is not None and (journal.read_only or not execute or Path(journal.path) != Path(journal_path)):
        raise ValueError(f"the journal handed in is {journal.path} (read-only: {journal.read_only}): an execution "
                         f"writes the journal it was asked for, {journal_path}")
    from reliquary.constants import PAYOUT_TIERS
    from reliquary.ledger import sources, watch_proof
    from reliquary.ledger.obligations import RATE_FROZEN, RatePolicy, build_ledger, day_start
    from reliquary.ledger.payout import Journal, PayoutConfig, incomplete_receipt, run_pass, write_receipt
    from reliquary.validator import corpus_periods as cp

    first_work = cp.period_of(day_start(pay_day - timedelta(days=history_days)))
    ceilings, pay_ceilings, rails, registry_present, registered, retired = {}, {}, {}, None, (), ()
    if prices == "registry":
        view = await sources.read_registry_ceilings()
        ceilings, pay_ceilings = view.ceilings, view.pay_ceilings
        rails, registry_present = dict(view.collector_from), view.present
        registered, retired = view.contract_tasks, view.retired_tasks
    rails.update({str(task): 0 for task in assume_collector if str(task) not in rails})
    source = sources.BucketArchives() if archives == "r2" else sources.DirectoryArchives(archives)
    refs = [ref for ref in await source.refs(work_from=first_work, full_tasks=rails)
            if ref.settled_at is None or ref.settled_at <= now]
    if prices == "api":
        jobs = {str(ref.document.get("job_id") or ref.task_id): ref.task_id for ref in refs}
        by_job = await asyncio.to_thread(sources.api_ceilings, api or sources.DEFAULT_API, list(jobs))
        ceilings = {jobs[job]: found for job, found in by_job.items()}
    contract_tasks = sources.contract_tasks_of(refs, registered)
    # Closed by the pass's time, as the archives are: the watch reads them at its head's.
    closings = await source.closings(contract_tasks, as_of=now)
    closing_late = sources.closing_late(contract_tasks, retired=retired, read=closings)
    # The rate frozen in each order's ceiling, and no fallback: an archive priced under no known ceiling owes
    # nothing the payer may pay (an anomaly), and the payer holds anything not valued at its frozen rate.
    policy = RatePolicy(mode=RATE_FROZEN)
    ledger = build_ledger(refs, ceilings=ceilings, rates=policy, terms=terms, pay_ceilings=pay_ceilings,
                          closings=closings.found, rails=rails, contracts=contract_tasks,
                          unreadable=closings.unreadable)
    opened, journal = journal, None
    subtensor = await _subtensor(network)
    try:
        config = PayoutConfig(netuid=netuid, collector_coldkey=collector_coldkey, collector_hotkey=collector_hotkey,
                              min_transfer_rao=min_transfer_rao, batch_size=batch_size, reserve_rao=reserve_rao,
                              era_period=era_period, payer=payer, payer_delay=payer_delay)
        chain = _payout_chain(subtensor, netuid=netuid, collector_coldkey=collector_coldkey,
                              collector_hotkey=collector_hotkey, payer=payer)
        journal = opened if opened is not None else Journal(journal_path, read_only=not execute)
        index = {"bucket": bucket, **(publish_with or {})}
        standing = await standing_announcements(journal, receipts, config=config, execute=execute, chain=chain,
                                                publish_with=publish_with, bucket=bucket)
        unpublished = await unpublished_paid_batches(receipts, strict=execute, **index)
        if not execute:
            signer = None
        elif signing_service:
            signer = _remote_signer(subtensor, netuid=netuid, collector_coldkey=collector_coldkey,
                                    collector_hotkey=collector_hotkey, payer=payer)
        else:
            signer = _wallet_signer(subtensor, wallet_name=wallet_name, wallet_path=wallet_path, netuid=netuid,
                                    collector_coldkey=collector_coldkey, collector_hotkey=collector_hotkey,
                                    payer=payer)
        async def read_burn():
            return await burn_rule(journal, now=now, archives=archives, prices=prices,
                                   assume_collector=assume_collector, index=index, max_rao=burn_max_rao,
                                   weekday=burn_weekday, api=api, pay_rails=rails)
        # Read last. The time passed since is counted from this reading, on the host's two clocks, which the
        # reading reads itself as it starts.
        watch = await watch_proof.read() if payer_delay > 0 else None
        try:
            receipt = await run_pass(ledger.obligations, journal=journal, chain=chain, config=config,
                                     collector_tasks=rails, closing_late=closing_late,
                                     contract_holds=ledger.contract_holds, contract_offsets=ledger.offsets,
                                     pass_day=pay_day, terms=terms, now=now,
                                     execute=execute, signer=signer, confirm_rao=confirm_rao,
                                     confirm_plan=confirm_plan, wait_seconds=wait_seconds, unpublished=unpublished,
                                     payout_tiers=PAYOUT_TIERS, announce_lead_seconds=announce_lead_seconds,
                                     auto_confirm_rao=auto_confirm_rao,
                                     published_announcements=standing["listed"], watch=watch,
                                     read_burn=read_burn if burn_max_rao is not None else None)
        except (Exception, asyncio.CancelledError) as exc:
            # Whatever the journal settled before the error goes in a receipt now, marked incomplete.
            if execute:
                partial = incomplete_receipt(journal, config=config, pass_day=pay_day, now=now, execute=True,
                                             error=exc)
                write_receipt(partial, receipts)
                journal.mark_receipted(partial["reported_batch_ids"])
            raise
        receipt["sources"] = {
            "archives": archives if archives == "r2" else f"directory {archives}", "archives_read": len(refs),
            "first_work_period": first_work, "history_days": history_days, "prices": prices,
            "registry_present": registry_present, "rate": policy.to_dict(), "collector_rails": rails,
            "assumed_collector_tasks": sorted(set(assume_collector)), "ledger_anomalies": len(ledger.anomalies),
            "as_of_supplied": as_of_supplied, "journal": str(journal_path)}
        receipt["announcement_receipts"] = {"rebuilt": standing["rebuilt"], "published": standing["published"]}
        path = write_receipt(receipt, receipts)
        if execute:
            journal.mark_receipted(receipt["reported_batch_ids"])
    finally:
        if journal is not None and opened is None:
            journal.close()
        from reliquary.infrastructure.chain import close_subtensor

        await close_subtensor(subtensor)
    return receipt, path


async def burn_rule(journal, *, now: float, archives: str, prices: str, assume_collector, index: Mapping | None,
                    max_rao: int, weekday: int | None = 0, api: str | None = None, pay_rails: Mapping | None = None):
    """The rule a pass moves the collector's surplus to the burn account by (``payout.BurnRule``): what the
    collector-rail tasks keep, read as a surplus burn reads it (``surplus_inputs``). What cannot be read is a reason
    not to know what the collector owes: the pass then moves nothing, and executes no move that stands, and its
    payments go on."""
    from reliquary.constants import PAYOUT_BURN_COLDKEY
    from reliquary.ledger.payout import BurnRule

    if PAYOUT_BURN_COLDKEY is None:
        raise ValueError("this release pins no burn account (reliquary/payout_burn_account.py)")
    try:
        held = await surplus_inputs(journal, now=now, archives=archives, prices=prices,
                                    assume_collector=assume_collector, strict=True, index=index, api=api)
    except Exception as exc:  # noqa: BLE001 - the payments go on; the move to the burn account waits
        why = f"what the collector-rail tasks keep could not be read: {type(exc).__name__}: {exc}"
        return BurnRule(account=PAYOUT_BURN_COLDKEY, max_rao=max_rao, cannot_know=(why[:500],), weekday=weekday)
    if pay_rails is not None and held["rails"] != pay_rails:
        held["cannot_know"].append("the collector rails changed after the payments were read")
    return BurnRule(account=PAYOUT_BURN_COLDKEY, max_rao=max_rao, bounds=held["bounds"], unsettled=held["unsettled"],
                    cannot_know=tuple(held["cannot_know"]), verify_rails=held["verify_rails"], weekday=weekday,
                    obligations=tuple(held["ledger"].obligations),
                    release_evidence=held["used"]["release_evidence"])


async def unpublished_paid_batches(receipts: Path, *, strict: bool, **index) -> list[str] | None:
    """The paid batches the executed receipts in ``receipts`` list and the
    bucket's public index does not. ``strict`` (an execution): an index that
    cannot be read raises; otherwise (a dry run, possibly without the bucket)
    None, not checked. ``index``: where and with which credentials the index
    is read (``bucket``, and the storage client's own arguments); by default
    the bucket of the archives, with its reading credentials."""
    from reliquary.ledger.receipts import local_paid_hashes, published_batches

    local = local_paid_hashes(receipts)
    if not local:
        return []
    try:
        published = await published_batches(**index)
    except Exception:
        if strict:
            raise
        return None
    return sorted(local - published)


async def standing_announcements(journal, receipts: Path, *, config, execute: bool, chain=None,
                                 bucket: str | None = None, publish_with: Mapping | None = None) -> dict:
    """What the public index says of the journal's standing announcements, before a pass:
    ``{"listed", "rebuilt", "published"}``.

    ``listed``: the announcements the index shows listed within ``PUBLICATION_GRACE_BLOCKS`` of their
    block, as (call hash, block): a pass executes an announced batch only when its own is among them. An
    empty set, with no read, when the journal has none standing. None when a dry run cannot read the index
    (not checked); an execution that cannot read it raises.

    An execution also writes, for each standing announcement the index does not list and that is still
    that young at the finalized head (``chain``), a receipt rebuilt from the journal (``rebuilt``, their
    file names): the pass that announced it stopped between the announcement's inclusion and its receipt,
    or its receipt was never published. With the publishing credentials (``publish_with``) it publishes
    them, the chain read again by the publisher, and reads the index again (``published``: how many it
    wrote); without them they wait for ``reliquary ledger publish --execute``, and the pass does not
    execute those batches. An older one gets no receipt: the pass removes its announcement. The index is
    read in ``bucket`` with the same credentials: where this pass publishes."""
    from reliquary.ledger.payout import journal_mismatch, rebuild_announcement_receipts
    from reliquary.ledger.receipts import publish, published_announcements

    found: dict = {"listed": set(), "rebuilt": [], "published": 0}
    if journal_mismatch(journal, config) is not None or not journal.announced():
        return found
    index = {"bucket": bucket, **(publish_with or {})}
    try:
        found["listed"] = await published_announcements(**index)
    except Exception:
        if execute:
            raise
        found["listed"] = None
        return found
    if not execute:
        return found
    rebuilt = rebuild_announcement_receipts(journal, receipts, published=found["listed"],
                                            head=await chain.finalized_block())
    found["rebuilt"] = [path.name for path in rebuilt]
    if rebuilt and publish_with is not None:
        results = await publish(rebuilt, execute=True, bucket=bucket, view=_standing_from(chain, config),
                                **publish_with)
        found["published"] = sum(1 for result in results if result["action"] == "written")
        found["listed"] = await published_announcements(**index)
    return found
# Ledger anomalies after which what a collector-rail task owes is not known: nothing is burned.
OWED_UNKNOWN = ("invalid_archive", "unvalued", "task_id_mismatch", "valued_by_fallback")


async def _collector_ledger(*, now: float, pay_day: date, terms, archives: str, prices: str, api: str | None,
                            history_days: int, assume_collector: list[str] = (), extra_tasks=(),
                            only_collector: bool = False):
    """(the ledger, each collector-rail task's first work period, the registry
    view or None, what was read), all read-only. Collector-rail tasks (and
    ``extra_tasks``) are read over their whole history: what is still owed
    never leaves view. Other tasks, unless ``only_collector``, over the last
    ``history_days``, to count what the weights pay. Valued at the rate frozen
    in each order's ceiling and no fallback: an archive priced under no known
    ceiling is an anomaly, and the payer holds anything not frozen."""
    from reliquary.ledger import sources
    from reliquary.ledger.obligations import RATE_FROZEN, RatePolicy, build_ledger, day_start
    from reliquary.ledger.surplus import archive_drain_proofs, drain_evidence
    from reliquary.validator import corpus_periods as cp

    first_work = cp.period_of(day_start(pay_day - timedelta(days=history_days)))
    ceilings, pay_ceilings, rails, view = {}, {}, {}, None
    if prices == "registry":
        view = await sources.read_registry_ceilings()
        ceilings, pay_ceilings, rails = view.ceilings, view.pay_ceilings, dict(view.collector_from)
    rails.update({str(task): 0 for task in assume_collector if str(task) not in rails})
    whole = set(rails) | {str(task) for task in extra_tasks}
    refs, closings, contracts, unreadable = [], {}, set(), ()
    jobs, drained = {}, set()
    archive_proofs, release_closings = {}, {}
    if whole or not only_collector:
        source = sources.BucketArchives() if archives == "r2" else sources.DirectoryArchives(archives)
        early, jobs = await drain_evidence(source, view, rails, now=now, api=api)
        listed = await source.refs(work_from=first_work, full_tasks=whole, tasks=whole if only_collector else None)
        refs = [ref for ref in listed if ref.settled_at is None or ref.settled_at <= now]
        drained, archive_proofs = archive_drain_proofs(listed, early.found, jobs, now=now)
        release_closings = early.found
        # The payer's offsets, closed by ``now`` as the archives are: what a closing takes is never owed.
        registered = () if view is None else view.contract_tasks
        contracts = sources.contract_tasks_of(refs, registered)
        other = contracts - set(rails)
        read = await source.closings(other, as_of=now) if other else sources.ClosingsRead({})
        closings, unreadable = {**early.found, **read.found}, (*early.unreadable, *read.unreadable)
    if prices == "api" and refs:
        jobs = {str(ref.document.get("job_id") or ref.task_id): ref.task_id for ref in refs}
        by_job = await asyncio.to_thread(sources.api_ceilings, api or sources.DEFAULT_API, list(jobs))
        ceilings = {jobs[job]: found for job, found in by_job.items()}
    policy = RatePolicy(mode=RATE_FROZEN)
    ledger = build_ledger(refs, ceilings=ceilings, rates=policy, terms=terms, pay_ceilings=pay_ceilings,
                          closings=closings, rails=rails, contracts=contracts, unreadable=unreadable)
    used = {"archives": archives if archives == "r2" else f"directory {archives}", "archives_read": len(refs),
            "first_work_period": first_work, "history_days": history_days, "prices": prices,
            "registry_present": None if view is None else view.present, "rate": policy.to_dict(),
            "collector_rails": rails, "assumed_collector_tasks": sorted(set(assume_collector)),
            "ledger_anomalies": len(ledger.anomalies),
            "settled": sorted({(ref.task_id, int(ref.work_period)) for ref in refs if ref.task_id in whole}),
            "closings": sorted(closings), "job_drains": jobs, "proven_drains": drained,
            "archive_proofs": archive_proofs, "release_closings": release_closings}
    return ledger, rails, view, used


@ledger_app.command("burn-surplus")
def burn_surplus_command(
    collector_coldkey: str = typer.Option(..., "--collector-coldkey", help="the collector's coldkey (SS58)"),
    collector_hotkey: str = typer.Option(..., "--collector-hotkey", help="the collector's hotkey (SS58)"),
    cap: float = typer.Option(None, "--cap", help="the most burned per UTC day, in alpha (needed to execute)"),
    reserve: float = typer.Option(0.0, "--reserve", help="alpha of the collector's stake never burned"),
    unsettled_days: float = typer.Option(7.0, "--unsettled-days", help="days back collector-rail work awaiting its "
                                                                        "audit is held back, at its period ceiling "
                                                                        "(the audit window)"),
    ahead_days: float = typer.Option(2.0, "--ahead-days", help="days past now each collector-rail task's work "
                                                               "periods to come are kept, at the most one of its "
                                                               "periods of the last --unsettled-days owed"),
    journal: Path = typer.Option(DEFAULT_JOURNAL, "--journal", help="the payer's one journal (shared with pay)"),
    receipts: Path = typer.Option(DEFAULT_RECEIPTS, "--receipts", help="directory the receipt is written to"),
    as_of: str = typer.Option(None, "--as-of", help="dry run only: ISO time; default: now"),
    archives: str = typer.Option("r2", "--archives", help="'r2' (read-only; the only source an execution reads) "
                                                          "or, for a dry run, a local directory"),
    prices: str = typer.Option("registry", "--prices", help="'registry' (needed to execute) or 'none'"),
    assume_collector: list[str] = typer.Option([], "--assume-collector", help="dry run only: count TASK as on "
                                                                             "the collector rail"),
    network: str = typer.Option("archive", "--network", help="the chain endpoint"),
    netuid: int = typer.Option(81, "--netuid"),
    era_period: int = typer.Option(64, "--era-period", help="blocks the signed burn stays valid (power of two)"),
    execute: bool = typer.Option(False, "--execute", help="sign and send (default: a dry run)"),
    confirm_rao: int = typer.Option(None, "--confirm-rao", help="with --execute: the amount in rao, as the dry "
                                                                "run printed it; any other amount burns nothing"),
    payer: str = typer.Option(None, "--payer", help="dry run only: the payer account the journal belongs to "
                                                    "(as given to pay), so that what it has in flight is read"),
    payer_delay: int = typer.Option(0, "--payer-delay", help="dry run only, with --payer: the delay of its proxy, "
                                                             "as given to pay"),
    wallet_name: str = typer.Option(None, "--wallet-name", help="with --execute: the collector's wallet"),
    wallet_path: str = typer.Option(None, "--wallet-path", help="with --execute: where the wallet lives"),
    wait_seconds: float = typer.Option(600.0, "--wait-seconds", help="how long to wait for the burn to be final"),
    bucket: str = typer.Option(None, "--bucket", help="the bucket the pass publishes its receipts to, as the pass "
                                                      "names it: the published index is read there (default: "
                                                      f"{PUBLISH_BUCKET_VARIABLE}, else R2_BUCKET_ID; with "
                                                      f"{PUBLISH_ACCOUNT_VARIABLE}, one of the two must name it)"),
) -> None:
    """Burn the collector's surplus (burn_alpha): its stake beyond what it owes and its reserve, up to a cap.

    For each task on the collector rail the command keeps three terms: what it is owed in detail for the
    periods before the last --unsettled-days; what that window keeps (owed in detail, and each period with no
    archive yet at the most a period may ever pay); and its periods to come, up to --ahead-days past now, each
    at the most one of its periods of the window owed (at its ceiling while none has an archive). A late part
    of a period that has an archive already, and work awaiting audit past the window, are not kept: they are
    paid from what the collector holds when they come. A task on the rail with no cap or no frozen rate has no
    bound, and nothing is burned.

    Only the collector's coldkey can sign a burn: a payer's Transfer proxy does not allow burn_alpha. With
    --payer this is a dry run that reads the payer's journal and prints the amount; the burn of that amount is
    then signed with the collector's coldkey, outside this command.

    The published index of receipts is read where the pass publishes it: in --bucket, with the publishing
    identity (and in the storage account RELIQUARY_PAYOUT_PUBLISH_ACCOUNT_ID names, when set), as the pass reads
    it. An execution, and a dry run with --payer, whose amount is the one signed, give no amount when that index
    cannot be read; a dry run without --payer goes on without it."""
    from reliquary.ledger.obligations import RAO_PER_ALPHA

    if confirm_rao is not None and not execute:
        raise typer.BadParameter("--confirm-rao goes with --execute")
    if payer is not None and payer in (collector_coldkey, collector_hotkey):
        raise typer.BadParameter("--payer is an account other than the collector's")
    if payer_delay < 0 or (payer_delay and payer is None):
        raise typer.BadParameter("--payer-delay is the delay, in blocks, of the proxy --payer signs through")
    if execute and payer is not None:
        raise typer.BadParameter("a burn is signed by the collector's coldkey: a payer's Transfer proxy cannot burn. "
                                 "Run this without --execute for the amount, then sign burn_alpha of it with the "
                                 "collector's coldkey")
    if prices not in ("registry", "none"):
        raise typer.BadParameter(f"--prices is 'registry' or 'none', got {prices!r}")
    if execute:
        if cap is None or not wallet_name:
            raise typer.BadParameter("--execute needs --cap and the collector's --wallet-name")
        if prices != "registry" or archives != "r2" or assume_collector:
            raise typer.BadParameter("--execute counts what is owed from the registry and the bucket's archives: "
                                     "--prices registry, --archives r2, no --assume-collector")
        if as_of:
            raise typer.BadParameter("--execute burns as of now: --as-of is for a dry run")
    for name, value in (("--cap", cap), ("--reserve", reserve), ("--unsettled-days", unsettled_days),
                        ("--ahead-days", ahead_days)):
        if value is not None and (not math.isfinite(value) or value < 0):
            raise typer.BadParameter(f"{name} must be a finite amount >= 0")
    now = _parse_instant(as_of)
    index = _burn_index(bucket)
    receipt, path = asyncio.run(collect_burn(
        now=now, as_of_supplied=bool(as_of), archives=archives, prices=prices, network=network, netuid=netuid,
        collector_coldkey=collector_coldkey, collector_hotkey=collector_hotkey, journal_path=journal.expanduser(),
        receipts=receipts.expanduser(), cap_rao=0 if cap is None else math.floor(cap * RAO_PER_ALPHA),
        reserve_rao=math.floor(reserve * RAO_PER_ALPHA), unsettled_days=unsettled_days, ahead_days=ahead_days,
        era_period=era_period, assume_collector=assume_collector, execute=execute, confirm_rao=confirm_rao,
        wallet_name=wallet_name, wallet_path=wallet_path, wait_seconds=wait_seconds, payer=payer,
        payer_delay=payer_delay, index=index))
    typer.echo(render_burn(receipt, capped=cap is not None))
    typer.echo(f"receipt: {path}")
    if receipt.get("stopped"):
        raise typer.Exit(code=3)


async def surplus_inputs(journal, *, now: float, archives: str, prices: str, assume_collector=(), strict: bool,
                         index: Mapping | None = None, unsettled_days: float = 7.0, ahead_days: float = 2.0,
                         api: str | None = None) -> dict:
    """What a surplus burn, or a burn transfer of a pass (``pay-auto --burn``), keeps for the collector-rail tasks,
    read before it (read-only): ``{"ledger", "rails", "used", "published", "cannot_know", "unsettled", "bounds",
    "verify_rails", "paid_tasks"}``. ``cannot_know``: why what the collector owes is not known; any one of them
    holds every burn. ``strict``: an index of receipts that cannot be read is a reason not to know, where a dry
    run with no amount to sign goes on without it. ``index``: where, and with what identity, the published index
    of receipts is read (``_burn_index``); none: the archives' bucket, with the environment's identity. ``api``:
    the public order routes, where the status of a retired order's job is read (default ``sources.DEFAULT_API``)."""
    from reliquary.infrastructure.corpus_closing_store import closing_key
    from reliquary.ledger import sources
    from reliquary.ledger.obligations import PayTerms, utc_day
    from reliquary.ledger.surplus import REGISTRY_NOT_READ, reserve_terms

    paid_tasks = journal.paid_tasks()
    ledger, rails, view, used = await _collector_ledger(
        now=now, pay_day=utc_day(now), terms=PayTerms(), archives=archives, prices=prices, api=api,
        history_days=0, assume_collector=list(assume_collector), extra_tasks=paid_tasks, only_collector=True)
    cannot_know = []
    if view is not None and not view.present:
        cannot_know.append("the task registry is not in the bucket")
    cannot_know += [f"task {task} was paid by the collector and is not on the rail in the registry"
                    for task in sorted(paid_tasks - set(rails))]
    unknown = [a for a in ledger.anomalies if a.get("kind") in OWED_UNKNOWN and a.get("task_id") in rails]
    if unknown:
        cannot_know.append(f"{len(unknown)} archive(s) of collector-rail tasks could not be valued "
                           f"(first: {unknown[0]})")
    drains = used.pop("job_drains", {})
    proven = used.pop("proven_drains", ())
    archive_proofs = used.pop("archive_proofs", {})
    release_closings = used.pop("release_closings", {})
    unsettled, bounds, unbounded, closed = reserve_terms(
        rails, view, ledger.obligations, settled=used["settled"], closings=used["closings"], jobs=drains,
        drained=proven, now=now, unsettled_days=unsettled_days, ahead_days=ahead_days)
    used["ended_orders"] = {task: {"last_period": c.last, "released": c.released,
                                   **({"job_status": drains[task][1]} if task in drains else {})}
                            for task, c in closed.items()}
    release_evidence = {}
    for task, ended in closed.items():
        if not ended.released:
            continue
        proof = {"last_work_period": ended.last, **archive_proofs.get(task, {})}
        closing = release_closings.get(task)
        if task in proven and closing is not None:
            proof.update(type="closing", closing_key=closing_key(task), closed_at=closing.closed_at,
                         closing_sha256=closing.document_sha256)
        elif task in proven:
            proof.update(type="drained", job_id=view.retired_jobs[task], state="drained",
                         counts_complete=True, settled=drains[task][2])
        else:
            proof.update(type="audit_window", audit_window_days=unsettled_days)
        release_evidence[task] = proof
    used["release_evidence"] = release_evidence
    cannot_know += [f"collector-rail task {task} has no cap or no frozen rate: nothing bounds what it may "
                    "still be owed" for task in unbounded]
    if view is None:
        cannot_know.append(REGISTRY_NOT_READ)
    # A second witness beside the registry: the public index of receipts, read where the pass publishes
    # it. Transfers it lists while the registry shows no rail were paid for a task the bounds do not hold.
    # An execution, or a dry run whose amount a person signs (--payer), that cannot read it gives no amount.
    try:
        published = await _published_transfers(strict=strict, **(index or {}))
    except Exception as exc:
        published = None
        cannot_know.append(f"the published index of receipts could not be read where the pass publishes it "
                           f"({_index_unread(exc)}): the transfers the collector paid are not known")
    if published and not rails:
        cannot_know.append(f"the published receipts list {published} transfer(s) the collector paid and the "
                           "registry shows no task on the collector rail: a collector rail has run")
    async def rails_unchanged():
        from reliquary.ledger.sources import read_registry_ceilings

        return view is not None and await read_registry_ceilings() == view

    return {"ledger": ledger, "rails": rails, "used": used, "published": published, "cannot_know": cannot_know,
            "unsettled": unsettled, "bounds": bounds, "verify_rails": rails_unchanged, "paid_tasks": paid_tasks}


async def collect_burn(*, now: float, archives: str, prices: str, network: str, netuid: int, collector_coldkey: str,
                       collector_hotkey: str, journal_path: Path, receipts: Path, cap_rao: int, reserve_rao: int,
                       era_period: int, assume_collector: list[str], execute: bool, confirm_rao: int | None,
                       wallet_name: str | None, wallet_path: str | None, wait_seconds: float,
                       unsettled_days: float = 7.0, as_of_supplied: bool = False, payer: str | None = None,
                       payer_delay: int = 0, ahead_days: float = 2.0, index: Mapping | None = None):
    """What the collector owes (read-only), then one surplus burn; returns (receipt, receipt path). ``payer``:
    the account the journal belongs to when it is not the collector's coldkey; a dry run only. ``index``: where,
    and with what identity, the published index of receipts is read (``_burn_index``); none: the archives'
    bucket, with the environment's identity."""
    from reliquary.ledger.obligations import utc_day
    from reliquary.ledger.payout import BURN_BUFFER_RAO, Journal, PayoutConfig, incomplete_receipt, write_receipt
    from reliquary.ledger.surplus import SURPLUS_RECEIPT_SCHEMA, run_burn

    journal = Journal(journal_path, read_only=not execute)
    subtensor = None
    try:
        held = await surplus_inputs(journal, now=now, archives=archives, prices=prices,
                                    assume_collector=assume_collector, strict=execute or payer is not None,
                                    index=index, unsettled_days=unsettled_days, ahead_days=ahead_days)
        ledger, rails, used, published = held["ledger"], held["rails"], held["used"], held["published"]
        cannot_know, unsettled, bounds = held["cannot_know"], held["unsettled"], held["bounds"]
        rails_unchanged, paid_tasks = held["verify_rails"], held["paid_tasks"]
        if payer is not None:
            reserve_rao = max(reserve_rao, BURN_BUFFER_RAO)
        subtensor = await _subtensor(network)
        config = PayoutConfig(netuid=netuid, collector_coldkey=collector_coldkey, collector_hotkey=collector_hotkey,
                              min_transfer_rao=0, reserve_rao=reserve_rao, era_period=era_period, payer=payer,
                              payer_delay=payer_delay)
        chain = _payout_chain(subtensor, netuid=netuid, collector_coldkey=collector_coldkey,
                              collector_hotkey=collector_hotkey, payer=payer)
        signer = (_wallet_signer(subtensor, wallet_name=wallet_name, wallet_path=wallet_path, netuid=netuid,
                                 collector_hotkey=collector_hotkey) if execute and not cannot_know else None)
        try:
            receipt = await run_burn(ledger.obligations, journal=journal, chain=chain, config=config,
                                     collector_tasks=rails, now=now, cap_rao=cap_rao, unsettled=unsettled,
                                     bounds=bounds, cannot_know=cannot_know, verify_rails=rails_unchanged,
                                     execute=execute, signer=signer, confirm_rao=confirm_rao,
                                     wait_seconds=wait_seconds)
        except (Exception, asyncio.CancelledError) as exc:
            if execute:
                partial = incomplete_receipt(journal, config=config, pass_day=utc_day(now), now=now, execute=True,
                                             error=exc, schema=SURPLUS_RECEIPT_SCHEMA)
                write_receipt(partial, receipts, prefix="burn")
                journal.mark_receipted(partial["reported_batch_ids"])
            raise
        used.pop("settled", None)
        receipt["sources"] = {**used, "unsettled_days": unsettled_days, "ahead_days": ahead_days,
                              "as_of_supplied": as_of_supplied, "journal": str(journal_path),
                              "paid_tasks": sorted(paid_tasks), "published_transfers": published}
        path = write_receipt(receipt, receipts, prefix="burn")
        if execute:
            journal.mark_receipted(receipt["reported_batch_ids"])
    finally:
        journal.close()
        if subtensor is not None:
            from reliquary.infrastructure.chain import close_subtensor

            await close_subtensor(subtensor)
    return receipt, path


@ledger_app.command("burn-record")
def burn_record_command(
    extrinsic_hash: str = typer.Argument(..., help="the hash of the burn's extrinsic (0x...)"),
    block: int = typer.Option(..., "--block", help="the finalized block that holds it"),
    collector_coldkey: str = typer.Option(..., "--collector-coldkey", help="the collector's coldkey (SS58)"),
    collector_hotkey: str = typer.Option(..., "--collector-hotkey", help="the collector's hotkey (SS58)"),
    payer: str = typer.Option(None, "--payer", help="the payer account the journal belongs to, as given to pay"),
    journal: Path = typer.Option(DEFAULT_JOURNAL, "--journal", help="the payer's one journal"),
    receipts: Path = typer.Option(DEFAULT_RECEIPTS, "--receipts", help="directory the receipt is written to"),
    network: str = typer.Option("archive", "--network", help="the chain endpoint"),
    netuid: int = typer.Option(81, "--netuid"),
    execute: bool = typer.Option(False, "--execute", help="write it in the journal (default: a dry run)"),
) -> None:
    """Enter in the journal a burn the collector's coldkey signed outside it, as read on the chain.

    With a payer, burn-surplus only prints the amount: the collector's coldkey signs burn_alpha itself. This
    gives that burn its receipt and counts it against its day's cap. Nothing is signed: the extrinsic must be in
    the finalized block named, have succeeded, and show one AlphaBurned of the collector's own stake. A dry run
    by default."""
    if payer is not None and payer in (collector_coldkey, collector_hotkey):
        raise typer.BadParameter("--payer is an account other than the collector's")
    if block < 1:
        raise typer.BadParameter("--block is the number of the finalized block that holds the extrinsic")
    receipt, path = asyncio.run(collect_burn_record(
        extrinsic_hash=extrinsic_hash, block=block, collector_coldkey=collector_coldkey,
        collector_hotkey=collector_hotkey, payer=payer, journal_path=journal.expanduser(),
        receipts=receipts.expanduser(), network=network, netuid=netuid, execute=execute))
    typer.echo(f"{receipt['mode'].upper()} record of burn {receipt['recorded_extrinsic']} in block "
               f"{receipt['recorded_block']}")
    for batch in receipt["batches"]:
        typer.echo(f"  {batch['batch_id']}: {batch['burn_rao']} rao ({batch['burn_rao'] / 1e9:.9f} alpha) on "
                   f"{receipt['pass_day']} (UTC), {receipt['burned_today_rao']} rao counted that day; "
                   f"{batch['call']} signed by {batch['signed_by']}: {batch['detail']}")
    typer.echo(f"receipt: {path}")
    if receipt.get("stopped"):
        typer.echo(f"  STOPPED: {receipt['stopped']}")
        raise typer.Exit(code=3)
    if not execute:
        typer.echo("  dry run: nothing written (add --execute to record it)")


async def collect_burn_record(*, extrinsic_hash: str, block: int, collector_coldkey: str, collector_hotkey: str,
                              payer: str | None, journal_path: Path, receipts: Path, network: str, netuid: int,
                              execute: bool):
    """Read the burn on the chain and, with ``execute``, enter it in the journal; returns (receipt, path)."""
    from reliquary.ledger.payout import Journal, PayoutConfig, write_receipt
    from reliquary.ledger.surplus import record_burn

    handle = Journal(journal_path, read_only=not execute)
    subtensor = None
    try:
        subtensor = await _subtensor(network)
        config = PayoutConfig(netuid=netuid, collector_coldkey=collector_coldkey, collector_hotkey=collector_hotkey,
                              payer=payer)
        chain = _payout_chain(subtensor, netuid=netuid, collector_coldkey=collector_coldkey,
                              collector_hotkey=collector_hotkey, payer=payer)
        receipt = await record_burn(journal=handle, chain=chain, config=config, extrinsic_hash=extrinsic_hash,
                                    block=block, now=time.time(), execute=execute)
        path = write_receipt(receipt, receipts, prefix="burn")
        if execute:
            handle.mark_receipted(receipt["reported_batch_ids"])
    finally:
        handle.close()
        if subtensor is not None:
            from reliquary.infrastructure.chain import close_subtensor

            await close_subtensor(subtensor)
    return receipt, path


async def _published_transfers(*, strict: bool, **index) -> int | None:
    """How many transfers the public index says the collector paid. ``strict``
    (an execution, or a dry run with a payer): an index that cannot be read
    raises; otherwise (a dry run, possibly without the bucket) None, not
    checked. ``index``: where and with which credentials it is read
    (``bucket``, and the storage client's own arguments); by default the
    bucket of the archives, with its reading credentials."""
    from reliquary.ledger.receipts import published_transfers

    try:
        return await published_transfers(**index)
    except Exception:
        if strict:
            raise
        return None


def _burn_index(bucket: str | None) -> dict:
    """Where burn-surplus reads the published index, and with what identity: where the pass publishes it. The
    publishing identity when one of its variables is set, the environment's when none is (``_index_identity``);
    the bucket as the pass names it (``_publish_bucket``). With a publishing account
    (``PUBLISH_ACCOUNT_VARIABLE``), the index is in that account: refused before anything is read without the
    publishing identity, whose credentials are the ones sent there (the environment's are the archives')."""
    index_with = _index_identity("burn-surplus")
    if not index_with and os.environ.get(PUBLISH_ACCOUNT_VARIABLE, "").strip():
        raise typer.BadParameter(f"{PUBLISH_ACCOUNT_VARIABLE} names the storage account the receipts are published "
                                 f"in: burn-surplus reads the published index there with the publishing identity "
                                 f"({PUBLISH_KEY_VARIABLES[0]} and {PUBLISH_KEY_VARIABLES[1]}, "
                                 f"{PUBLISH_TOKEN_VARIABLE} too for temporary credentials), not with the archives' "
                                 "credentials")
    return {"bucket": _publish_bucket(bucket, index_with), **index_with}


def _index_unread(exc: BaseException) -> str:
    """Why the published index could not be read, said without the bucket's own text: it can name the storage
    account."""
    from reliquary.ledger.receipts import NotAnIndex

    if isinstance(exc, NotAnIndex):
        return "the object does not read as the index of published receipts"
    refused = credentials_refused(exc)
    if refused is not None:
        return f"the bucket refused the credentials it was read with: {refused}"
    return f"{type(exc).__name__}, the bucket's answer left out"


def _kept_terms(entry: Mapping, alpha) -> str:
    """A task's three kept terms (``surplus.kept``), as a dry run prints them."""
    start = entry.get("window_from_period")
    window = (f"owed {alpha(entry['window_owed_rao'])} + awaiting audit {alpha(entry['unsettled_rao'])}")
    if "ahead_periods" not in entry:
        ahead = "no bound"
    elif entry.get("ended"):
        ahead = "order ended, none"
    else:
        ahead = (f"{entry['ahead_periods']} x {alpha(entry['ahead_per_period_rao'])} ({entry['ahead_basis']}), "
                 f"periods {entry['ahead_first_period']} to {entry['ahead_last_period']}")
    return (f"owed before period {start} {alpha(entry['owed_before_window_rao'])}"
            f" + window {alpha(entry['window_rao'])} ({window})"
            f" + to come {alpha(entry['ahead_rao'])} ({ahead})")


def render_burn(receipt, *, capped: bool) -> str:
    from reliquary.ledger.obligations import RAO_PER_ALPHA

    def alpha(rao) -> str:
        return "?" if rao is None else f"{int(rao) / RAO_PER_ALPHA:.9f}"

    lines = [f"{receipt['mode'].upper()} surplus burn (collector {receipt['collector_coldkey']})"
             + (" INCOMPLETE" if receipt.get("incomplete") else "")]
    if receipt.get("payer"):
        lines.append(f"  the journal is payer {receipt['payer']}'s: it cannot burn. The collector's coldkey signs "
                     "burn_alpha of the amount below")
    if "collector_stake_rao" in receipt:
        nonce = receipt.get("nonce") or {}
        lines += [f"  stake {alpha(receipt['collector_stake_rao'])} alpha at block {receipt['finalized_block']}: "
                  f"owed {alpha(receipt['owed_rao'])}, awaiting audit {alpha(receipt['unsettled_rao'])}, periods "
                  f"to come {alpha(receipt.get('ahead_rao'))}, kept for the rails "
                  f"{alpha(receipt.get('kept_rao'))}, in flight "
                  f"{alpha(receipt['in_flight_rao'])}, reserve {alpha(receipt['reserve_rao'])}, surplus "
                  f"{alpha(receipt['surplus_rao'])}; nonce {nonce.get('chain')} on chain, {nonce.get('journal')} "
                  "expected by the journal"]
        for task, entry in sorted((receipt.get("kept_by_task") or {}).items()):
            lines.append(f"    {task}: keeps {alpha(entry['kept_rao'])} = " + _kept_terms(entry, alpha))
        lines.append(f"  already burned on {receipt['pass_day']} (UTC) {alpha(receipt['burned_today_rao'])}; this "
                     f"pass burns {alpha(receipt['planned_rao'])} alpha ({receipt['planned_rao']} rao)"
                     + ("" if capped else " -- no --cap given: nothing"))
    for batch in receipt.get("unreported", []) + receipt.get("recovered", []) + receipt.get("batches", []):
        lines.append(f"  {batch['kind']} {batch['batch_id']} {batch['state']} nonce {batch['nonce']} "
                     f"block {batch['block_number']}: {batch['detail']}")
    lines.append(f"  burned {alpha(receipt['burned']['rao'])} alpha; paid {receipt['paid']['transfers']} "
                 f"transfer(s) settled here")
    if receipt.get("stopped"):
        lines.append(f"  STOPPED: {receipt['stopped']}")
    elif receipt["mode"] != "execute" and receipt.get("planned_rao") and capped and receipt.get("payer"):
        lines.append(f"  to burn it: SubtensorModule.burn_alpha(hotkey {receipt['collector_hotkey']}, amount "
                     f"{receipt['planned_rao']}, netuid {receipt['netuid']}), signed by the collector's coldkey")
    elif receipt["mode"] != "execute" and receipt.get("planned_rao") and capped:
        lines.append(f"  to burn it: --execute --confirm-rao {receipt['planned_rao']}")
    return "\n".join(lines)


@ledger_app.command("collector-status")
def collector_status_command(
    collector_hotkey: str = typer.Option(..., "--collector-hotkey", help="the collector's hotkey (SS58)"),
    collector_coldkey: str = typer.Option(None, "--collector-coldkey", help="its coldkey, to read its stake"),
    before: float = typer.Option(None, "--before", help="MinerBurned (0 to 1) read just before a tier release"),
    fraction: float = typer.Option(None, "--fraction", help="the tier's fraction (0 to 1), with --before"),
    from_fraction: float = typer.Option(0.0, "--from-fraction", help="the fraction before the release (0 to 1)"),
    network: str = typer.Option("finney", "--network"),
    netuid: int = typer.Option(81, "--netuid"),
) -> None:
    """Read MinerBurned and the collector's UID, coldkey, incentive and stake from the chain. Read-only.

    With --before and --fraction (and --from-fraction for a later tier): whether the release landed."""
    from reliquary.ledger import sources

    if (before is None) != (fraction is None):
        raise typer.BadParameter("--before and --fraction go together")
    for name, value in (("--before", before), ("--fraction", fraction), ("--from-fraction", from_fraction)):
        if value is not None and not 0.0 <= value <= 1.0:
            raise typer.BadParameter(f"{name} is a share from 0 to 1 (1 % is 0.01), got {value}")
    if fraction is not None and from_fraction >= 1.0:
        raise typer.BadParameter("--from-fraction 1 leaves nothing burning: MinerBurned cannot tell a tier")

    async def read():
        subtensor = await _subtensor(network)
        try:
            return await sources.read_collector_status(subtensor, netuid, collector_hotkey=collector_hotkey,
                                                       collector_coldkey=collector_coldkey)
        finally:
            from reliquary.infrastructure.chain import close_subtensor

            await close_subtensor(subtensor)

    status = asyncio.run(read())
    typer.echo(f"block {status['block']} (last epoch {status['last_step']}, tempo {status['tempo']}): MinerBurned "
               f"{status['miner_burned']:.6f} ({status['miner_burned']:.4%}), stake transfers "
               f"{'open' if status['transfer_toggle'] else 'CLOSED'}")
    lag = 1 + (status["commit_reveal_period"] if status["commit_reveal"] else 0)
    typer.echo(f"commit-reveal {'on, period ' + str(status['commit_reveal_period']) if status['commit_reveal'] else 'off'}"
               f": a release shows in MinerBurned from the {lag}th tempo after every validator runs it; "
               f"immunity period {status['immunity_period']} blocks")
    if status["uid"] is None:
        typer.echo(f"collector {collector_hotkey}: NOT REGISTERED on netuid {netuid}")
    else:
        immune_until = status["registered_at"] + status["immunity_period"]
        typer.echo(f"collector {collector_hotkey}: UID {status['uid']}, coldkey {status['coldkey']}"
                   + (f" (THE OWNER'S: {', '.join(status['held_by_owner'])}; the chain keeps its incentive)"
                      if status["held_by_owner"] else "")
                   + f", incentive {status['incentive']:.6f}, emission {status['emission_alpha']:.6f} alpha last epoch, "
                     f"registered at block {status['registered_at']} (immune until about block {immune_until})")
    if status["stake_rao"] is not None:
        typer.echo(f"collector stake: {status['stake_rao'] / 1e9:.9f} alpha")
    if before is not None:
        check = sources.tier_check(before, fraction, status["miner_burned"], from_fraction=from_fraction,
                                   collector_incentive=status["incentive"])
        share = ("" if check["collector_share"] is None else
                 f"; the collector's part of the unpaid share is {check['collector_share']:.4f} (expected "
                 f"{fraction:.4f}): {'ok' if check['collector_share_within'] else 'off'}")
        typer.echo(f"tier {from_fraction:.4f} -> {fraction:.4f}: MinerBurned expected {check['expected']:.6f} (from "
                   f"{before:.6f}), now {check['now']:.6f}" + share + " -> "
                   + ("AS EXPECTED" if check["landed"] else f"NOT YET: read it again after tempo {lag}"))


@ledger_app.command("journal-init")
def journal_init_command(
    collector_coldkey: str = typer.Option(..., "--collector-coldkey", help="the collector's coldkey (SS58)"),
    collector_hotkey: str = typer.Option(..., "--collector-hotkey", help="the collector's hotkey (SS58)"),
    reason: str = typer.Option(..., "--reason", help="why the journal starts, or is re-aligned, here: kept in it"),
    resync: bool = typer.Option(False, "--resync", help="re-align an initialised journal to the chain's nonce, "
                                                        "once what the signing key signed outside it is "
                                                        "checked"),
    payer: str = typer.Option(None, "--payer", help="the account that signs when it is not the collector's "
                                                    "coldkey (SS58): its Transfer proxy. Default: the collector's "
                                                    "coldkey signs"),
    change_payer: bool = typer.Option(False, "--change-payer", help="hand an initialised journal over to the "
                                                                    "account --payer names (or, without --payer, "
                                                                    "back to the collector's coldkey), at that "
                                                                    "account's nonce on chain"),
    journal: Path = typer.Option(DEFAULT_JOURNAL, "--journal"),
    receipts: Path = typer.Option(DEFAULT_RECEIPTS, "--receipts", help="the local receipts, checked against the "
                                                                       "journal"),
    network: str = typer.Option("archive", "--network"),
    netuid: int = typer.Option(81, "--netuid"),
    bucket: str = typer.Option(None, "--bucket", help="the bucket the pass publishes its receipts to, as the pass "
                                                      "names it: the published index is read there (default: "
                                                      f"{PUBLISH_BUCKET_VARIABLE}, else R2_BUCKET_ID; with "
                                                      f"{PUBLISH_ACCOUNT_VARIABLE} and the publishing identity, "
                                                      "one of the two must name it)"),
) -> None:
    """Start the payer's journal at the signing account's nonce on chain, re-align it (--resync), or hand it
    over to another signing account (--change-payer).

    Refused while the bucket's published receipts, or the local ones, list a paid batch the journal does not
    hold: that journal is not the one that paid it (restore the one that did). The published index is read
    where the pass reads it: in --bucket, with the publishing identity when its variables are set (the
    environment's identity when none is). The bucket is named as the pass names it: --bucket, else
    RELIQUARY_PAYOUT_PUBLISH_BUCKET, else R2_BUCKET_ID; with the publishing identity and
    RELIQUARY_PAYOUT_PUBLISH_ACCOUNT_ID, --bucket or that variable must name it, and the command is refused
    before it reads anything when neither does. It reads the chain and the bucket, and writes only the
    journal."""
    if resync and change_payer:
        raise typer.BadParameter("--resync keeps the signing account, --change-payer replaces it: one at a time")
    if payer is not None and payer in (collector_coldkey, collector_hotkey):
        raise typer.BadParameter("--payer is an account other than the collector's: leave it out when the "
                                 "collector's coldkey signs")
    index_with = _index_identity("journal-init")
    bucket = _publish_bucket(bucket, index_with)
    result = asyncio.run(collect_journal_init(
        collector_coldkey=collector_coldkey, collector_hotkey=collector_hotkey, reason=reason, resync=resync,
        journal_path=journal.expanduser(), receipts=receipts.expanduser(), network=network, netuid=netuid,
        payer=payer, change_payer=change_payer, bucket=bucket, index_with=index_with))
    typer.echo(result)


def _index_identity(command: str) -> dict:
    """The identity a command run beside the pass reads the published index with, the one the pass reads it
    with: the publishing identity (``PUBLISH_KEY_VARIABLES``, and its token) when one of its variables is set;
    the environment's (``READ_KEY_VARIABLES``) when none is. A part of the publishing identity is refused: the
    environment's does not stand in for it."""
    names = (*PUBLISH_KEY_VARIABLES, PUBLISH_TOKEN_VARIABLE)
    if not any(os.environ.get(name, "").strip() for name in names):
        return {}
    if not all(os.environ.get(name, "").strip() for name in PUBLISH_KEY_VARIABLES):
        raise typer.BadParameter(f"{command} reads the published index with the publishing identity once one of "
                                 f"{', '.join(names)} is set: set {PUBLISH_KEY_VARIABLES[0]} and "
                                 f"{PUBLISH_KEY_VARIABLES[1]} ({PUBLISH_TOKEN_VARIABLE} too for temporary "
                                 "credentials), or none of them to read with the environment's identity")
    return _publish_credentials()


async def collect_journal_init(*, collector_coldkey: str, collector_hotkey: str, reason: str, resync: bool,
                               journal_path: Path, receipts: Path, network: str, netuid: int,
                               published=None, payer: str | None = None, change_payer: bool = False,
                               bucket: str | None = None, index_with: Mapping | None = None) -> str:
    """``bucket`` and ``index_with``: where the published index is read, and with what identity (none: the
    environment's), as the pass reads it."""
    from reliquary.ledger.payout import Journal, PayoutError
    from reliquary.ledger.receipts import NotAnIndex, local_paid_hashes, published_batches

    try:
        paid = (set(await published_batches(bucket=bucket, **(index_with or {}))) if published is None
                else set(published))
    except NotAnIndex as exc:
        from reliquary.ledger.plan_check import redact

        raise typer.BadParameter(f"{redact(str(exc))}. The paid batches it lists are not known, so {journal_path} is "
                                 "not checked against them and is left as it is. A person reads that object "
                                 "first") from None
    except Exception as exc:
        refused = credentials_refused(exc)
        if refused is None:
            _raise_unnamed(exc)
            raise
        variables = (*PUBLISH_KEY_VARIABLES, PUBLISH_TOKEN_VARIABLE) if index_with else READ_KEY_VARIABLES
        raise typer.BadParameter(f"the bucket refused the credentials the published index was read with "
                                 f"({refused}): {', '.join(variables)}. The paid batches it lists are not known, so "
                                 f"{journal_path} is not checked against them and is left as it is. No other "
                                 "credentials were tried") from exc
    paid |= local_paid_hashes(receipts)
    subtensor = await _subtensor(network)
    try:
        chain = _payout_chain(subtensor, netuid=netuid, collector_coldkey=collector_coldkey,
                              collector_hotkey=collector_hotkey, payer=payer)
        head = await chain.finalized_block()
        nonce = await chain.payer_nonce(head)
    finally:
        from reliquary.infrastructure.chain import close_subtensor

        await close_subtensor(subtensor)
    journal = Journal(journal_path)
    try:
        unknown = sorted(paid - journal.known_hashes())
        if unknown:
            raise typer.BadParameter(
                f"{len(unknown)} paid batch(es) in the published or local receipts are not in {journal_path} "
                f"(first: {unknown[0]}): it is not the journal that paid them. Restore the one that did")
        signs = "the collector's" if payer is None else f"payer {payer}'s"
        try:
            if change_payer:
                before = journal.change_payer(payer=payer, nonce=nonce, reason=reason)
                return (f"journal {journal_path} handed over from {before or 'the collector coldkey'} to "
                        f"{payer or 'the collector coldkey'}: expects nonce {nonce} at block {head}")
            if resync:
                if journal.meta() and journal.payer() != payer:
                    raise PayoutError(f"this journal's batches are signed by "
                                      f"{journal.payer() or 'the collector coldkey itself'}: name that account "
                                      "(--payer), or replace it with --change-payer")
                before = journal.resync(nonce=nonce, reason=reason)
                return f"journal {journal_path} re-aligned: expects nonce {nonce} (was {before}) at block {head}"
            journal.initialise(collector_coldkey=collector_coldkey, netuid=netuid, nonce=nonce, reason=reason,
                               payer=payer)
            return f"journal {journal_path} initialised at {signs} nonce {nonce} (block {head})"
        except PayoutError as exc:
            raise typer.BadParameter(str(exc)) from exc
    finally:
        journal.close()


@ledger_app.command("scan")
def scan_command(
    collector_hotkey: str = typer.Option(None, "--collector-hotkey", help="the collector's hotkey (SS58), as the "
                                         "pass names it: needed to read the chain"),
    journal: Path = typer.Option(DEFAULT_JOURNAL, "--journal", help="the payer's one journal (SQLite)"),
    network: str = typer.Option("archive", "--network", help="the chain endpoint (an archive node: the first runs "
                                                             "read blocks as old as the oldest open batch)"),
    max_blocks: int = typer.Option(None, "--max-blocks", help="the most blocks this run reads (default: 1200)"),
    reconcile: str = typer.Option(None, "--reconcile", help="BLOCK:EVENT, a finding a pass named (its block's "
                                  "number or hash, and the event's index in it), explained by --evidence. "
                                  "Reads nothing on the chain"),
    evidence: str = typer.Option(None, "--evidence", help="with --reconcile: what explains the finding"),
) -> None:
    """Read the finalized blocks the scan of the collector does not hold yet, under the journal's lock.

    A pass signs an execution only once the scan covers every block from the first of the batch's episode (its
    announcement's, or that of an older copy of its call standing before it) to the head it signs at, linked
    block by block by hash, and finds there no other execution of the batch's call, no unexplained transfer to
    its destinations, and no change of the collector's coldkey. A pass brings the scan the last blocks itself
    (at most 600); this command, run by its timer every 15 minutes, reads the rest,
    at most --max-blocks per run: back to the oldest open batch, then forward to the finalized head.

    Exits 4 when a pass holds the journal (nothing read), 3 when the kept blocks no longer link to the chain
    the node reads (a person looks), 1 on a read that failed (the next run reads again)."""
    from reliquary.ledger.payout import PayoutError
    from reliquary.ledger.payout_scan import SCAN_RUN_BLOCKS, ScanBroken

    if reconcile is not None:
        block, _, index = reconcile.rpartition(":")
        if not block or not index.isdigit():
            raise typer.BadParameter("--reconcile is BLOCK:EVENT: the block's number or hash, the event's index")
        if not evidence or not evidence.strip():
            raise typer.BadParameter("--reconcile needs --evidence: what explains the finding")
        with single_pass(journal.expanduser()) as held:
            if held is None:
                raise _busy(journal)
            try:
                done = _reconcile(held, int(block) if block.isdigit() else block, int(index), evidence)
            except PayoutError as exc:
                raise typer.BadParameter(str(exc)) from exc
        typer.echo(f"block {done['block_hash']}, event {done['event_index']}: reconciled ({done['reconciled']}). It "
                   "no longer holds a batch")
        return
    if not collector_hotkey:
        raise typer.BadParameter("name the collector's hotkey (--collector-hotkey): the chain is read for it")
    most = SCAN_RUN_BLOCKS if max_blocks is None else max_blocks
    if most < 1:
        raise typer.BadParameter("--max-blocks is a number of blocks, at least 1")
    with single_pass(journal.expanduser()) as held:
        if held is None:
            raise _busy(journal)
        try:
            done = asyncio.run(collect_scan(held, collector_hotkey=collector_hotkey, network=network,
                                            max_blocks=most))
        except ScanBroken as exc:
            typer.echo(f"the scan stopped: {exc}")
            raise typer.Exit(code=EXIT_STOPPED) from exc
        except PayoutError as exc:
            typer.echo(f"the scan read nothing more: {exc}. The next run reads again")
            raise typer.Exit(code=1) from exc
    typer.echo(f"the scan holds blocks {done['start_block']} to {done['cursor_block']} ({done['read_back']} read "
               f"back, {done['read_forward']} read forward); the finalized head is {done['head']}"
               + ("" if done["caught_up"] else ". The next run goes on"))


def _reconcile(handle, block, index: int, evidence: str) -> dict:
    from reliquary.ledger.payout import PayoutConfig, PayoutError
    from reliquary.ledger.payout_scan import reconcile

    meta = handle.meta()
    if "collector_coldkey" not in meta:
        raise PayoutError("this journal is not initialised")
    # The scan is the collector's: the hotkey is not read.
    config = PayoutConfig(netuid=int(meta["netuid"]), collector_coldkey=meta["collector_coldkey"],
                          collector_hotkey=meta["collector_coldkey"], payer=handle.payer())
    return reconcile(handle, config, block, index, evidence=evidence)


async def collect_scan(handle, *, collector_hotkey: str, network: str, max_blocks: int) -> dict:
    """One run of the scan of the journal's collector, on the journal the command holds."""
    from reliquary.ledger.payout import PayoutConfig, PayoutError
    from reliquary.ledger.payout_scan import scan

    meta = handle.meta()
    if "collector_coldkey" not in meta:
        raise PayoutError("this journal is not initialised")
    config = PayoutConfig(netuid=int(meta["netuid"]), collector_coldkey=meta["collector_coldkey"],
                          collector_hotkey=collector_hotkey, payer=handle.payer())
    subtensor = await _subtensor(network)
    try:
        chain = _payout_chain(subtensor, netuid=config.netuid, collector_coldkey=config.collector_coldkey,
                              collector_hotkey=config.collector_hotkey, payer=config.payer)
        return await scan(handle, chain, config, max_blocks=max_blocks)
    finally:
        from reliquary.infrastructure.chain import close_subtensor

        await close_subtensor(subtensor)


@ledger_app.command("burn-allow")
def burn_allow_command(
    count: int = typer.Argument(..., help="how many more signatures of the burn account are explained"),
    evidence: str = typer.Option(..., "--evidence", help="each extrinsic of the burn account, as read on the chain: "
                                                         "its block, its call, and why it was signed"),
    journal: Path = typer.Option(DEFAULT_JOURNAL, "--journal"),
) -> None:
    """Explain signatures of the burn account beyond one burn per transfer moved to it.

    The burner signs one burn_alpha per transfer the payer moved to the burn account. A pass with --burn moves
    nothing more there while the account's nonce is past that count and what a person explained here: its key
    signed something else, or a burn the chain refused was signed again. Read its extrinsics on the chain first."""
    from reliquary.ledger.payout import Journal, PayoutError

    handle = Journal(journal.expanduser())
    try:
        total = handle.allow_burn_signatures(count=count, evidence=evidence)
    except PayoutError as exc:
        raise typer.BadParameter(str(exc)) from exc
    finally:
        handle.close()
    typer.echo(f"{total} signature(s) of the burn account explained beyond one burn per transfer moved to it")


@ledger_app.command("settle")
def settle_command(
    batch_id: str = typer.Argument(..., help="the batch that stopped the payer"),
    landed: bool = typer.Option(None, "--landed/--not-landed", help="required: whether the batch's transfers "
                                                                    "were made, as read on the chain"),
    evidence: str = typer.Option(..., "--evidence", help="what was read: the extrinsic, its block, its events"),
    journal: Path = typer.Option(DEFAULT_JOURNAL, "--journal"),
    execution_block: int = typer.Option(None, "--execution-block", help="with --landed, for a batch whose "
                                        "announcement was removed or left the chain beside one the journal did "
                                        "not make: the finalized block of the execution that paid it. The "
                                        "command reads that block on the chain"),
    collector_hotkey: str = typer.Option(None, "--collector-hotkey", help="when the command reads the chain: "
                                         "the collector's hotkey (SS58). With --execution-block, the transfers "
                                         "read in that block must name it"),
    network: str = typer.Option("archive", "--network", help="when the command reads the chain: its endpoint (an "
                                                             "archive node: it reads blocks days back, with "
                                                             "their state)"),
    scan_blocks: int = typer.Option(None, "--scan-blocks", help="when the command reads the chain: the most "
                                    "blocks it reads to tell which executions of the batch's call paid "
                                    "(default: 21600, three days of chain)"),
) -> None:
    """Decide a batch that stopped the payer (foreign, unknown or mismatch), once the chain is read.

    --landed marks its obligations paid; --not-landed makes them due again. There is no default.

    Also a suspended batch, which stops no pass: its announcement was removed beside one the journal did
    not make. For such a batch, and for any whose row holds the removal of its announcement or whose
    announcement left the chain beside one the journal did not make, the person's word is not enough: the
    command reads the chain (--collector-hotkey, and --network for an archive node), for the payer that
    announced the batch, and settles nothing on a read that is incomplete or that it cannot tell apart.

    It reads every block of the batch's episode, with its events: from the first announcement of the
    batch's call (the journal's, or an older copy that stood then) to the block a pass read every copy gone
    at. --landed needs one execution of the call that paid there, and only one: --execution-block names its
    finalized block (a plain execution of the batch's call for the journal's payer and collector, whoever
    signed it, that consumed an announcement of the episode, and whose events are the batch's transfers).
    The removal and its nonce stay in the batch's history, and the next receipt lists the batch with that
    execution. --not-landed needs none, there or in any block since, and no copy of the announcement
    standing: the next pass then announces its transfers again."""
    from reliquary.ledger.payout import SCAN_BLOCKS, Journal, PayoutError, needs_execution_proof

    if landed is None:
        raise typer.BadParameter("say --landed or --not-landed: there is no default")
    if scan_blocks is not None and scan_blocks < 1:
        raise typer.BadParameter("--scan-blocks is a number of blocks, at least 1")
    most = SCAN_BLOCKS if scan_blocks is None else scan_blocks
    if execution_block is not None:
        if not landed:
            raise typer.BadParameter("--execution-block names the execution that paid: it goes with --landed")
        if not collector_hotkey:
            raise typer.BadParameter("--execution-block reads the transfers made in that block: name the "
                                     "collector's hotkey (--collector-hotkey)")
        try:
            said = asyncio.run(collect_settle_landed(batch_id, journal_path=journal.expanduser(),
                                                     block=execution_block, evidence=evidence,
                                                     collector_hotkey=collector_hotkey, network=network,
                                                     max_blocks=most))
        except PayoutError as exc:
            raise typer.BadParameter(str(exc)) from exc
        typer.echo(said)
        return
    handle = Journal(journal.expanduser())
    try:
        held = handle.batch(batch_id)
        # A batch that paid nothing beside an announcement the journal did not make: the chain says so too.
        reads = not landed and held is not None and needs_execution_proof(held) and held.get("gone_block") is not None
        if not reads:
            handle.settle_by_hand(batch_id, landed=landed, evidence=evidence)
    except PayoutError as exc:
        raise typer.BadParameter(str(exc)) from exc
    finally:
        handle.close()
    if reads:
        if not collector_hotkey:
            raise typer.BadParameter(f"batch {batch_id} stood announced beside an announcement this journal did "
                                     "not make: it paid nothing only if the chain shows it too. The command "
                                     "reads the chain as a pass does: name the collector's hotkey "
                                     "(--collector-hotkey)")
        try:
            said = asyncio.run(collect_settle_unpaid(batch_id, journal_path=journal.expanduser(), evidence=evidence,
                                                     collector_hotkey=collector_hotkey, network=network,
                                                     max_blocks=most))
        except PayoutError as exc:
            raise typer.BadParameter(str(exc)) from exc
        typer.echo(said)
        return
    typer.echo(f"batch {batch_id} settled as {'landed' if landed else 'paying nothing'}")


def _batch_payer(journal, batch_id: str) -> str | None:
    """The payer a settlement reads the chain for: the one that announced the batch, which is the journal's
    unless it changed payer since."""
    held = journal.batch(batch_id)
    return (held or {}).get("payer") or journal.payer()


async def collect_settle_unpaid(batch_id: str, *, journal_path: Path, evidence: str, collector_hotkey: str,
                                network: str, max_blocks: int) -> str:
    """Settle as paying nothing a batch whose announcement stood beside one the journal did not make, once the
    chain shows that no copy of it stands and that no execution of its call paid. The collector's coldkey
    and the subnet are the journal's own, the payer the one that announced the batch."""
    from reliquary.ledger.payout import Journal, PayoutConfig, PayoutError, settle_on_no_execution

    handle = Journal(journal_path)
    try:
        meta = handle.meta()
        if "collector_coldkey" not in meta:
            raise PayoutError("this journal is not initialised")
        config = PayoutConfig(netuid=int(meta["netuid"]), collector_coldkey=meta["collector_coldkey"],
                              collector_hotkey=collector_hotkey, payer=_batch_payer(handle, batch_id))
        subtensor = await _subtensor(network)
        try:
            chain = _payout_chain(subtensor, netuid=config.netuid, collector_coldkey=config.collector_coldkey,
                                  collector_hotkey=config.collector_hotkey, payer=config.payer)
            read = await settle_on_no_execution(handle, chain, config, batch_id, evidence=evidence,
                                                max_blocks=max_blocks)
        finally:
            from reliquary.infrastructure.chain import close_subtensor

            await close_subtensor(subtensor)
    finally:
        handle.close()
    return (f"batch {batch_id} settled as paying nothing: {read['detail']}. The next pass announces its "
            "transfers again")


async def collect_settle_landed(batch_id: str, *, journal_path: Path, block: int, evidence: str,
                                collector_hotkey: str, network: str, max_blocks: int) -> str:
    """Settle a batch as landed on the execution of its call in finalized block ``block``, read on the chain.
    The collector's coldkey and the subnet are the journal's own, the payer the one that announced the batch."""
    from reliquary.ledger.payout import Journal, PayoutConfig, PayoutError, settle_on_execution

    handle = Journal(journal_path)
    try:
        meta = handle.meta()
        if "collector_coldkey" not in meta:
            raise PayoutError("this journal is not initialised")
        config = PayoutConfig(netuid=int(meta["netuid"]), collector_coldkey=meta["collector_coldkey"],
                              collector_hotkey=collector_hotkey, payer=_batch_payer(handle, batch_id))
        subtensor = await _subtensor(network)
        try:
            chain = _payout_chain(subtensor, netuid=config.netuid, collector_coldkey=config.collector_coldkey,
                                  collector_hotkey=collector_hotkey, payer=config.payer)
            execution = await settle_on_execution(handle, chain, config, batch_id, block=block, evidence=evidence,
                                                  max_blocks=max_blocks)
        finally:
            from reliquary.infrastructure.chain import close_subtensor

            await close_subtensor(subtensor)
    finally:
        handle.close()
    return (f"batch {batch_id} settled as landed ({_settled_as(execution)}), on {execution['detail']}. The next "
            "receipt lists it with that execution")


def _settled_as(execution) -> str:
    """How a batch settled on an execution read on the chain stands: paid as planned, or paid otherwise."""
    from reliquary.ledger.payout import BATCH_FINALIZED

    return ("paid as planned" if execution["state"] == BATCH_FINALIZED
            else "paid, not as planned: a person must check where the stake went, then settle it again")


@ledger_app.command("withdraw")
def withdraw_command(
    batch_id: str = typer.Argument(..., help="a batch that was announced and is not paid"),
    reason: str = typer.Option(..., "--reason", help="why its announcement is removed"),
    journal: Path = typer.Option(DEFAULT_JOURNAL, "--journal"),
) -> None:
    """Have an announced batch's announcement removed from the chain, never executed.

    Nothing is signed here: the next pay --execute sends the removal (Proxy.remove_announcement, signed by the
    payer), and the batch's obligations are due again once it landed. Also for a batch that stopped the payer
    (foreign, unknown) while its announcement may still stand: it cannot be settled as paying nothing before."""
    from reliquary.ledger.payout import Journal, PayoutError

    handle = Journal(journal.expanduser())
    try:
        handle.withdraw(batch_id, reason=reason, by_person=True)
    except PayoutError as exc:
        raise typer.BadParameter(str(exc)) from exc
    finally:
        handle.close()
    typer.echo(f"batch {batch_id}: its announcement is removed by the next pass that executes")


@ledger_app.command("clear-held")
def clear_held_command(
    coldkey: str = typer.Option(None, "--coldkey", help="a coldkey held after failed transfers"),
    obligation: list[str] = typer.Option([], "--obligation", help="an obligation id (repeatable)"),
    evidence: str = typer.Option(..., "--evidence", help="why the destination can be paid now"),
    journal: Path = typer.Option(DEFAULT_JOURNAL, "--journal"),
) -> None:
    """Plan again the obligations of a coldkey held after failed transfers, once its problem is fixed."""
    from reliquary.ledger.payout import Journal, PayoutError

    handle = Journal(journal.expanduser())
    try:
        cleared = handle.clear_held(evidence=evidence, coldkey=coldkey, obligation_ids=obligation)
    except PayoutError as exc:
        raise typer.BadParameter(str(exc)) from exc
    finally:
        handle.close()
    typer.echo(f"{cleared} obligation(s) cleared")


@ledger_app.command("find-nonce")
def find_nonce_command(
    collector_coldkey: str = typer.Option(..., "--collector-coldkey"),
    nonce: int = typer.Option(..., "--nonce"),
    from_block: int = typer.Option(..., "--from-block"),
    to_block: int = typer.Option(..., "--to-block"),
    network: str = typer.Option("archive", "--network"),
    netuid: int = typer.Option(81, "--netuid"),
    payer: str = typer.Option(None, "--payer", help="the account that signs when it is not the collector's "
                                                    "coldkey: its extrinsics are the ones searched"),
) -> None:
    """Which extrinsic the signing account (the collector's coldkey, or --payer) signed at a nonce, in a range
    of blocks. Read-only."""
    async def find():
        subtensor = await _subtensor(network)
        try:
            chain = _payout_chain(subtensor, netuid=netuid, collector_coldkey=collector_coldkey,
                                  collector_hotkey=collector_coldkey, payer=payer)
            return await chain.find_nonce(nonce, from_block, to_block)
        finally:
            from reliquary.infrastructure.chain import close_subtensor

            await close_subtensor(subtensor)

    found = asyncio.run(find())
    typer.echo(json.dumps(found, indent=1, sort_keys=True) if found else
               f"no extrinsic of {payer or collector_coldkey} at nonce {nonce} in blocks {from_block}-{to_block}")


@ledger_app.command("publish")
def publish_command(
    receipts: Path = typer.Option(DEFAULT_RECEIPTS, "--receipts", help="directory of the receipts to publish"),
    bucket: str = typer.Option(None, "--bucket", help="the bucket (default: R2_BUCKET_ID)"),
    execute: bool = typer.Option(False, "--execute", help="write them (default: list what would be written)"),
    network: str = typer.Option("finney", "--network", help="the chain endpoint read before a receipt that "
                                                            "shows an announced call is written"),
) -> None:
    """Publish executed passes' receipts as public JSON in the bucket, each once, with an index.

    A dry run by default. Dry-run receipts are never published. A receipt that shows the transfers of an
    announced call is held while the payer still holds an announcement of that call that no published receipt
    lists, 600 blocks or more after it landed: whoever read them could execute it. It is published by a later
    run, once that announcement has left the chain.

    The chain's head is read again once a receipt and its line of the index are in the bucket, and written
    in that line as the proof of when its announcements could be read. A proof 600 blocks or more after an
    announcement (``late``), or none (``missing``: a later run writes it), is said beside the receipt: that
    announcement is never executed, and a pass removes it."""
    from reliquary.ledger.receipts import publish

    paths = sorted(receipts.expanduser().glob("*.json"))
    try:
        results = asyncio.run(publish(paths, execute=execute, bucket=bucket,
                                      view=_standing_view(network) if execute else None))
    except Exception as exc:
        _raise_unnamed(exc)
        raise
    for result in results:
        said = result["action"] == "held" or result.get("proof") in ("late", "missing")
        typer.echo(f"{result['action']:<18} {result.get('key') or result['path']}"
                   + (f" (proof {result['proof']})" if result.get("proof") else "")
                   + (f": {result['detail']}" if said else ""))
    if not execute and any(r["action"] == "would_write" for r in results):
        typer.echo("dry run: nothing written (add --execute to publish)")


@ledger_app.command("verify-receipts")
def verify_receipts_command(
    base_url: str = typer.Option(..., "--base-url", help="the public address of the receipts: the bucket's "
                                                         "public root, or its reliquary/public/payouts/ prefix"),
    network: str = typer.Option("archive", "--network", help="a node that serves the receipts' blocks (an "
                                                             "archive node for old ones)"),
    chain: bool = typer.Option(True, "--chain/--no-chain", help="also find every paid batch's and every "
                                                                "announcement's extrinsic in its block"),
    as_json: bool = typer.Option(False, "--json", help="print the verdict as JSON"),
) -> None:
    """Check the collector's public payout receipts, with no credential: the index, read as the publisher and
    the pass read it (its schema, its lines, each an object naming one receipt once), each receipt against
    itself and its index line, and (default) every extrinsic it names against the block it names. Exit 1 on
    any problem: an index that does not read as one verifies nothing, and is one. Exit 5 when there is none
    and a block it names could not be read: the verification is incomplete (INCOMPLETE; in JSON, ``complete``
    false), and is not OK."""
    from reliquary.ledger.burn_receipts import check_burn_link
    from reliquary.ledger.receipts import NotAnIndex
    from reliquary.ledger.verify import Verdict, chain_blocks, fetch_index, read_public, verify

    refused = None
    try:
        index, receipts = read_public(base_url, index_with=fetch_index)
    except NotAnIndex as exc:
        refused = Verdict(problems=[f"{exc}: no receipt it names is verified"])

    async def run():
        if refused is not None:
            return refused
        if not chain:
            return await verify(index, receipts)
        subtensor = await _subtensor(network)
        try:
            async def check(receipt, batch):
                return await check_burn_link(subtensor, receipt, batch)

            return await verify(index, receipts, blocks=chain_blocks(subtensor), burn_check=check)
        finally:
            with contextlib.suppress(Exception):
                await subtensor.close()

    verdict = asyncio.run(run())
    if as_json:
        typer.echo(json.dumps(verdict.to_dict(), indent=2, sort_keys=True))
    else:
        typer.echo(f"{verdict.receipts} receipt(s), {verdict.paid_batches} paid batch(es), "
                   f"{verdict.announced_batches} announced, {verdict.extrinsics_found} extrinsic(s) found on chain")
        for line in verdict.unread:
            typer.echo(f"  unread: {line}")
        for line in verdict.problems:
            typer.echo(f"  PROBLEM: {line}")
        typer.echo("NOT OK" if not verdict.ok else "INCOMPLETE" if not verdict.complete else "OK")
    if not verdict.ok:
        raise typer.Exit(code=1)
    if not verdict.complete:
        raise typer.Exit(code=EXIT_INCOMPLETE)


def render_payout(receipt) -> str:
    from reliquary.ledger.obligations import RAO_PER_ALPHA

    def alpha(rao) -> str:
        return "?" if rao is None else f"{int(rao) / RAO_PER_ALPHA:.9f}"

    def count(name) -> int:
        return int((receipt.get(name) or {}).get("obligations") or 0)

    lines = [f"{receipt['mode'].upper()} pass of {receipt['pass_day']} (collector {receipt['collector_coldkey']})"
             + (" INCOMPLETE" if receipt.get("incomplete") else "")]
    if receipt.get("payer"):
        delay = receipt.get("payer_delay")
        lines.append(f"  signed by payer {receipt['payer']}, as a proxy of the collector's coldkey"
                     + (f", with a delay of {delay} block(s): batches are announced, then executed" if delay else ""))
    if "collector_stake_rao" in receipt:
        nonce = receipt.get("nonce") or {}
        lines.append(f"  stake {alpha(receipt['collector_stake_rao'])} alpha at block {receipt['finalized_block']}, "
                     f"in flight {alpha(receipt['in_flight_rao'])}, available {alpha(receipt['available_rao'])}; "
                     f"nonce {nonce.get('chain')} on chain, {nonce.get('journal')} expected by the journal")
        lines.append(f"  floor {alpha(receipt['min_transfer_rao'])} alpha per destination = "
                     f"{receipt['min_transfer_tao']:.9f} TAO at {receipt['alpha_price_tao']:.9f} TAO per alpha "
                     f"({receipt['min_transfer_source']}; price: {receipt['alpha_price_source']}); batches of at "
                     f"most {receipt['batch_size']}")
        lines.append(f"  due {receipt['due']['obligations']} ({alpha(receipt['due']['rao'])} alpha); paid by the "
                     f"weights, never here: {receipt['native_rail']['obligations']} "
                     f"({alpha(receipt['native_rail']['rao'])})")
        held = receipt.get("held") or {}
        lines.append(f"  planned {receipt['planned']['transfers']} transfer(s), {alpha(receipt['planned']['rao'])} "
                     f"alpha, plan {receipt.get('plan_digest')}; deferred under the floor "
                     f"{count('deferred_below_minimum')}, unfunded {count('unfunded')}, ownerless {count('ownerless')}")
        if receipt.get("confirmed_by") == "rule":
            lines.append(f"  confirmed by rule, no person: an unattended pass announces up to "
                         f"{alpha(receipt.get('auto_confirm_rao'))} alpha")
        lines.append("  held for a person: " + ", ".join(f"{name.replace('_', ' ')} {int(v.get('obligations') or 0)}"
                                                         for name, v in held.items())
                     + f"; due in the journal but in no archive {count('journal_only')}")
        if receipt.get("contract_closing_late"):
            lines.append("  retired contract orders with no closing yet (their pay held whole): "
                         + ", ".join(receipt["contract_closing_late"]))
    watch = receipt.get("watch")
    if watch:
        seen = watch.get("observation")
        lines.append("  announcement watch: "
                     + (f"observed at {seen['at_utc']}, block {seen['block']}, collector {seen['collector']}, "
                        f"payer {seen['payer'] or 'none'} (run {seen['run_id']}), new announcements "
                        + (seen.get("new_announcements") or "not said")
                        + (f" ({', '.join(seen['blocked_by'])})" if seen.get("blocked_by") else "")
                        if seen else "no observation read")
                     + (f"; nothing is announced: {watch['refusal']}" if watch.get("refusal") else ""))
    for held in receipt.get("suspended_batches") or []:
        lines.append(f"  suspended batch {held['batch_id']} ({held['transfers']} transfer(s), {alpha(held['rao'])} "
                     f"alpha, call {held['call_hash']}): removed beside an announcement this journal did not make, "
                     f"no copy left at block {held['gone_block']}. Its obligations are not announced again until "
                     f"a person settles it (reliquary ledger settle {held['batch_id']} --not-landed, or --landed "
                     "--execution-block N on the execution that paid it)")
    for batch in receipt.get("announced", []):
        total = sum(int(t["amount_rao"]) for t in batch["transfers"])
        lines.append(f"  announced batch {batch['batch_id']} ({len(batch['transfers'])} transfer(s), {alpha(total)} "
                     f"alpha, call {batch['announcement']['call_hash']}) {batch['status']}: {batch['detail']}"
                     + ("; its announcement is not in the published index: it is not executed until a published "
                        "receipt lists it" if batch.get("published") is False else ""))
    for batch in receipt.get("unreported", []) + receipt.get("recovered", []) + receipt.get("batches", []):
        lines.append(f"  batch {batch['batch_id']} {batch['state']} nonce {batch['nonce']} "
                     f"block {batch['block_number']}: {batch['detail']}")
    lines.append(f"  paid {receipt['paid']['transfers']} transfer(s), {alpha(receipt['paid']['rao'])} alpha, "
                 f"fees {receipt['paid']['fee_tao']:.9f} TAO")
    moved = receipt.get("moved_to_burn") or {}
    if moved.get("batches"):
        lines.append(f"  moved to the burn account: {moved['batches']} transfer(s), {alpha(moved.get('rao'))} alpha")
    burn = receipt.get("burn")
    if burn:
        lines.append(f"  burn account {burn.get('account')}: "
                     + (f"{alpha(burn['planned_rao'])} alpha planned" if burn.get("planned_rao") else "nothing moved")
                     + (f" (batch {burn['batch_id']})" if burn.get("batch_id") else "")
                     + (f"; held: {burn['held']}" if burn.get("held") else "")
                     + (f"; surplus {alpha(burn['surplus_rao'])} alpha" if "surplus_rao" in burn else ""))
    if receipt.get("stopped"):
        lines.append(f"  STOPPED: {receipt['stopped']}")
    elif receipt["mode"] != "execute" and receipt.get("planned", {}).get("rao"):
        lines.append(f"  to pay this plan: --execute --confirm-rao {receipt['planned']['rao']} "
                     f"--confirm-plan {receipt['plan_digest']}")
    return "\n".join(lines)


async def _subtensor(network: str):
    import bittensor as bt

    subtensor = bt.AsyncSubtensor(network=network)
    await asyncio.wait_for(subtensor.initialize(), timeout=120.0)
    return subtensor


def _payout_chain(subtensor, **kwargs):
    from reliquary.ledger.payout_chain import SubtensorPayoutChain

    return SubtensorPayoutChain(subtensor, **kwargs)


def _wallet_signer(subtensor, *, wallet_name: str, wallet_path: str | None, netuid: int, collector_hotkey: str,
                   collector_coldkey: str | None = None, payer: str | None = None):
    """The signer of an execution: the collector's wallet, or with ``payer`` the wallet of that account, which
    signs as the collector's proxy. A wallet that is not the account named is refused before anything is read."""
    import bittensor as bt

    from reliquary.ledger.payout_chain import ProxySigner, WalletSigner

    wallet = bt.Wallet(name=wallet_name, path=wallet_path) if wallet_path else bt.Wallet(name=wallet_name)
    if payer is None:
        return WalletSigner(subtensor, wallet, netuid=netuid, collector_hotkey=collector_hotkey)
    if str(wallet.coldkeypub.ss58_address) != payer:
        raise typer.BadParameter(f"wallet {wallet_name!r} is not the payer {payer}: --wallet-name is the wallet "
                                 "of the account --payer names")
    return ProxySigner(subtensor, wallet, netuid=netuid, collector_coldkey=collector_coldkey,
                       collector_hotkey=collector_hotkey)


def _remote_signer(subtensor, *, netuid: int, collector_coldkey: str, collector_hotkey: str, payer: str):
    """The signer of an execution whose payer's key is in the signing service: this machine holds the client
    certificate of that service, and no key that moves stake."""
    from reliquary.ledger.payout_remote import RemotePayerSigner
    from reliquary.signer.payout_client import PayoutSignerClient

    try:
        client = PayoutSignerClient.from_environment(expected_payer=payer)
    except (RuntimeError, ValueError, OSError) as exc:
        raise typer.BadParameter(f"--signing-service: {exc}") from exc
    return RemotePayerSigner(subtensor, client, payer=payer, netuid=netuid, collector_coldkey=collector_coldkey,
                             collector_hotkey=collector_hotkey)


def _with_first_seen(item, first_seen: dict[str, float]):
    from dataclasses import replace

    if item.reason == "awaiting_audit" and item.since is None and item.job_id in first_seen:
        return replace(item, since=first_seen[item.job_id])
    return item


def _load_first_seen(path: Path | None) -> dict[str, float]:
    if path is None or not path.exists():
        return {}
    return {str(k): float(v) for k, v in json.loads(path.read_text()).items()}


__all__ = ["collect_burn", "collect_burn_record", "collect_journal_init", "collect_payout", "collect_report",
           "ledger_app", "render_burn", "render_payout", "standing_announcements", "unpublished_paid_batches"]
