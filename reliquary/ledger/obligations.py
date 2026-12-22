"""Miner pay obligations, due one UTC day after the work.

A settled period archive (``corpus_period_settlement``, or the RL ledger's,
of the same shape) says what each hotkey earned in that period of work:
``rewards_by_hotkey``, in shares of the miners' emission per period, already
held to the period's budget, min(cap, price x verified units). An order froze,
with its price ceiling, the miner alpha per period its prices were converted
at (``pay.price_ceiling.miner_alpha_per_period``). A share times that rate is
alpha at the order's own prices: what its verified units came to under the
settler's rules (output tokens at the output price; with an input price,
prompt tokens at the input price too; on an auction, each lease at its own
price).

Each (order, period, hotkey, unit type) is one obligation:

- ``amount_rao``: whole rao of alpha, rounded down, never more than the
  period's budget, nor an optional budget for the whole order;
- ``obligation_id``: a hash of (order, period, hotkey, unit type) and the
  archive's origin entry (the entry it was first settled under), the same
  every time it is computed and whatever other archives are present, so a
  payer can pay each one once;
- states: ``earned`` (the period settled, so its audit is final) while its UTC
  day is still open, ``held`` (the day closed: the dispute window), then
  ``due`` on the first pass at or after J+1 12:00 UTC, or the first pass after
  a late settlement. ``reserved``, ``submitted``, ``finalized`` and
  ``reconciled`` belong to a payer: this ledger stops at ``due``;
- a period that ended unsettled owes nothing yet: it is listed as awaiting
  audit, with its age, and never cancelled.

The order is the archive's task id (its bucket prefix, as the weight setter
trusts it). A work period settled in several archives (verdicts that arrived
after it was paid) gives one part per archive, each keyed by its origin entry.
An archive requeued to an earlier entry (``replaces_entry_period``) hides the
one it replaces and keeps its origin (``origin_entry_period``), so its
obligations keep their ids.

Valuation is strict: in ``frozen`` mode an archive is valued only at the
ceiling its own price was set with. With no such ceiling it is ``unvalued``
(an anomaly, no obligation) unless a fallback (the order's latest ceiling, the
chain's rate) is opted into, and then each obligation says so in
``rate_source``. An RL archive (``rl_ledger``) is valued the same way when it
records its order's price (``max_price_per_token``, pool share per token) and
pricing (auction or contract); one that records neither (written before RL
orders could be on the collector rail) stays unvalued, and RL never falls back
to the order's latest ceiling. An order budget is spent in settlement order, so a part that
settles later never takes budget from work already allocated.

Two instants per obligation: ``earned_at``, when its archive settled (the due
date counts from it), and ``earn_at``, the end of its work period, a protocol
fact no copy or migration moves: a payer looks the hotkey's owner up there.

Pure: no I/O and no clock. ``sources`` reads, ``cli`` runs. Nothing here holds
a key or moves alpha.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta, timezone
from fractions import Fraction

from reliquary.protocol.release_contract import canonical_sha256
from reliquary.validator import corpus_periods as cp

RAO_PER_ALPHA = 10**9
OBLIGATION_ID_SCHEMA = "reliquary/obligation/v2"

# What an obligation pays for, from what its archive was priced on.
UNIT_OUTPUT_TOKENS = "output_tokens"
# Input-priced: output tokens at the output price and prompt tokens at the input price,
# split together by value (the archive keeps no per-hotkey split of the two).
UNIT_OUTPUT_AND_PROMPT_TOKENS = "output_and_prompt_tokens"
# An RL period: accepted rollouts at their lease price and first scans at their own rule,
# settled together by the RL ledger (the archive keeps no per-hotkey split of the two). Still a
# pool share of the period, valued at the order's ceiling rate like a corpus period's.
UNIT_RL_ROLLOUTS = "rl_rollouts"
# No price ceiling: the period's cap split by verified tokens.
UNIT_PERIOD_SHARE = "period_share"
UNIT_TYPES = (UNIT_OUTPUT_TOKENS, UNIT_OUTPUT_AND_PROMPT_TOKENS, UNIT_RL_ROLLOUTS, UNIT_PERIOD_SHARE)

# The RL ledger's archives (``rl_ledger.RL_PERIOD_ARCHIVE_SCHEMA``).
RL_ARCHIVE_SCHEMA = "reliquary/rl-async-period/v1"
RL_MECHANISM = "rl-async"
# The pricings under which an RL archive records the ceiling it was settled under.
RL_PRICED = ("auction", "contract")

EARNED, HELD, DUE = "earned", "held", "due"
RESERVED, SUBMITTED, FINALIZED, RECONCILED = "reserved", "submitted", "finalized", "reconciled"
STATES = (EARNED, HELD, DUE, RESERVED, SUBMITTED, FINALIZED, RECONCILED)
# The states this ledger gives: past ``due``, an obligation is the payer's to move.
LEDGER_STATES = (EARNED, HELD, DUE)

# Where each converting rate came from (``Obligation.rate_source``).
RATE_FROZEN = "frozen"                # the ceiling the archive was paid under
RATE_FROZEN_LATEST = "frozen_latest"  # the order's latest ceiling: the archive's price is not among those known
RATE_CHAIN = "chain"                  # the chain's miner alpha per period
RATE_FIXED = "fixed"                  # given by the operator
RATE_MODES = (RATE_FROZEN, RATE_CHAIN, RATE_FIXED)
# What a frozen valuation may fall back to when no ceiling matches, each only when opted into.
FALLBACK_LATEST, FALLBACK_CHAIN = "latest", "chain"
FALLBACKS = (FALLBACK_LATEST, FALLBACK_CHAIN)

# Why an obligation was cut (``Obligation.capped``).
CAPPED_PERIOD_BUDGET = "period_budget"
CAPPED_ORDER_BUDGET = "order_budget"
# A period's rewards over its budget by at most this share of it are float rounding, as the
# weight setter reads them (``paid > cap * (1 + 1e-9)``): held to the budget, not reported.
FLOAT_SLACK = Fraction(1, 10**9)

# How an order's job is priced (``Ceiling.pricing``; the registry's ``pricing`` param).
PRICING_AUCTION = "auction"
PRICING_FIXED = "fixed"

DAY_SECONDS = 86_400

# A contract order's residual debt is taken from at most this share of what the hotkey earned on the task.
MAX_TASK_SHARE = 0.5
# Why every collector-rail obligation of a contract order is held, whatever its due time (``Ledger.contract_holds``):
# no closing document of the order was read yet, or the one read cannot be parsed. Its debts are taken only once a
# valid closing is read, so nothing of the order is paid before.
CLOSING_MISSING = "contract_closing_missing"
CLOSING_UNREADABLE = "contract_closing_unreadable"


@dataclass(frozen=True, slots=True)
class PayTerms:
    """When obligations fall due. Every field is a setting, not a protocol rule.

    ``lag_days``: an obligation of work day D is due on the pass of D + lag.
    The default is the approved lag the pass pays at (``cli.APPROVED_TERMS``),
    which the watch's own plan reads too: the two change together.
    ``pay_at_seconds``: the pass's time of day, in seconds after 00:00 UTC.
    ``hold_seconds``: the least time from settlement to due; a settlement
    later than that before a pass waits for the next one.
    ``escalate_after_seconds``: work awaiting audit longer than this is
    flagged for a manual decision (never cancelled)."""

    lag_days: int = 1
    pay_at_seconds: int = 12 * 3600
    hold_seconds: float = 0.0
    escalate_after_seconds: float = 7 * DAY_SECONDS

    def __post_init__(self) -> None:
        if isinstance(self.lag_days, bool) or not isinstance(self.lag_days, int) or self.lag_days < 0:
            raise ValueError(f"lag_days must be a whole number of days >= 0, got {self.lag_days!r}")
        if (isinstance(self.pay_at_seconds, bool) or not isinstance(self.pay_at_seconds, int)
                or not 0 <= self.pay_at_seconds < DAY_SECONDS):
            raise ValueError(f"pay_at_seconds must be a whole second of the day, got {self.pay_at_seconds!r}")
        for name in ("hold_seconds", "escalate_after_seconds"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) \
                    or value < 0:
                raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")

    def to_dict(self) -> dict:
        return {"lag_days": self.lag_days, "pay_at_utc": _clock_of(self.pay_at_seconds),
                "hold_seconds": float(self.hold_seconds),
                "escalate_after_seconds": float(self.escalate_after_seconds)}


@dataclass(frozen=True, slots=True)
class Ceiling:
    """A price ceiling an order was paid under, as ``pay.price_ceiling`` shows it
    (``cp.price_view``). ``pricing``: ``"auction"`` for a job priced by auction,
    ``"fixed"`` for one paid at the ceiling, None when unknown."""

    miner_alpha_per_period: float
    max_price_pool_share_per_token: float | None = None
    max_price_alpha_per_mtoken: float | None = None
    set_at: float | None = None
    max_price_input_pool_share_per_token: float | None = None
    max_price_input_alpha_per_mtoken: float | None = None
    pricing: str | None = None

    def __post_init__(self) -> None:
        rate = self.miner_alpha_per_period
        if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isfinite(rate) or rate <= 0:
            raise ValueError(f"a ceiling needs a positive miner alpha per period, got {rate!r}")
        if self.pricing not in (None, PRICING_AUCTION, PRICING_FIXED):
            raise ValueError(f"pricing must be {PRICING_AUCTION!r}, {PRICING_FIXED!r} or None, got {self.pricing!r}")

    @classmethod
    def from_view(cls, view: Mapping, *, pricing: str | None = None) -> Ceiling:
        """From ``pay.price_ceiling`` (``cp.price_view``) or the registry params' view."""
        return cls(miner_alpha_per_period=float(view["miner_alpha_per_period"]),
                   max_price_pool_share_per_token=_optional_float(view.get("max_price_pool_share_per_token")),
                   max_price_alpha_per_mtoken=_optional_float(view.get("max_price_alpha_per_mtoken")),
                   set_at=_optional_float(view.get("set_at")),
                   max_price_input_pool_share_per_token=_optional_float(
                       view.get("max_price_input_pool_share_per_token")),
                   max_price_input_alpha_per_mtoken=_optional_float(view.get("max_price_input_alpha_per_mtoken")),
                   pricing=pricing)

    def to_dict(self) -> dict:
        return {"miner_alpha_per_period": self.miner_alpha_per_period,
                "max_price_pool_share_per_token": self.max_price_pool_share_per_token,
                "max_price_alpha_per_mtoken": self.max_price_alpha_per_mtoken, "set_at": self.set_at,
                "max_price_input_pool_share_per_token": self.max_price_input_pool_share_per_token,
                "max_price_input_alpha_per_mtoken": self.max_price_input_alpha_per_mtoken,
                "pricing": self.pricing}


@dataclass(frozen=True, slots=True)
class RatePolicy:
    """How a share of the miners' emission becomes alpha (owner decision; a setting).

    ``frozen`` (default): the miner alpha per period of the ceiling the archive
    was paid under, and nothing else unless ``fallbacks`` allows it (each such
    obligation is labelled); ``chain``: ``alpha_per_period`` (the chain's miner
    alpha per period) for every archive; ``fixed``: ``alpha_per_period`` as
    given."""

    mode: str = RATE_FROZEN
    alpha_per_period: float | None = None
    # Frozen mode only: what an archive whose price matches no known ceiling may be valued at instead
    # (``latest``: the order's latest ceiling; ``chain``: ``alpha_per_period``). None by default: unvalued.
    fallbacks: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.mode not in RATE_MODES:
            raise ValueError(f"rate mode must be one of {RATE_MODES}, got {self.mode!r}")
        if any(f not in FALLBACKS for f in self.fallbacks):
            raise ValueError(f"fallbacks must be among {FALLBACKS}, got {self.fallbacks!r}")
        if FALLBACK_CHAIN in self.fallbacks and self.alpha_per_period is None:
            raise ValueError("the chain fallback needs alpha_per_period")
        rate = self.alpha_per_period
        if rate is not None and (isinstance(rate, bool) or not isinstance(rate, (int, float))
                                 or not math.isfinite(rate) or rate <= 0):
            raise ValueError(f"alpha_per_period must be positive, got {rate!r}")
        if self.mode != RATE_FROZEN and rate is None:
            raise ValueError(f"rate mode {self.mode!r} needs alpha_per_period")

    def to_dict(self) -> dict:
        return {"mode": self.mode, "alpha_per_period": self.alpha_per_period, "fallbacks": list(self.fallbacks)}


@dataclass(frozen=True, slots=True)
class ArchiveRef:
    """One period archive as read: its key and body, and when it was written
    (the object's time; None when unknown)."""

    task_id: str
    work_period: int
    entry_period: int
    document: Mapping
    settled_at: float | None = None


@dataclass(frozen=True, slots=True)
class Closing:
    """An ended contract task's closing document: the debts its contracts could not take, in pool share by
    hotkey, and when it was written (the object's time)."""

    task_id: str
    closed_at: float
    residual: Mapping[str, float]


@dataclass(frozen=True, slots=True)
class Obligation:
    obligation_id: str
    task_id: str
    job_id: str | None
    work_period: int
    entry_period: int
    part: int
    # The entry the archive was first settled under: part of the id, stable whatever else is present.
    origin_entry: int
    hotkey: str
    unit_type: str
    # Verified output tokens when the archive can tell them per hotkey (a fixed
    # ceiling on output tokens alone), else None.
    units: int | None
    # The settled reward this obligation pays, in shares of the miners' emission
    # per period, after any cut to the period's budget.
    pool_share: float
    alpha_per_share: float
    rate_source: str
    amount_rao: int
    capped: str | None
    work_day: date
    period_end: float
    earned_at: float
    due_at: float
    # The end of the work period: the immutable instant a payer looks the hotkey's owner up at (D5).
    earn_at: float
    archived_rail: str | None = None
    # The price ceiling whose rate values it (``valued_under``); None for a rate that is no ceiling's.
    price_ceiling: Ceiling | None = None
    # Before a contract debt was taken from it (None when nothing was); ``amount_rao`` is what is left.
    gross_rao: int | None = None
    offset_rao: int = 0

    @property
    def alpha(self) -> float:
        return self.amount_rao / RAO_PER_ALPHA

    def state_at(self, now: float) -> str | None:
        return state_at(self, now)

    def to_dict(self) -> dict:
        return {"obligation_id": self.obligation_id, "task_id": self.task_id, "job_id": self.job_id,
                "work_period": self.work_period, "entry_period": self.entry_period, "part": self.part,
                "origin_entry": self.origin_entry,
                "hotkey": self.hotkey, "unit_type": self.unit_type, "units": self.units,
                "pool_share": self.pool_share, "alpha_per_share": self.alpha_per_share,
                "rate_source": self.rate_source, "amount_rao": self.amount_rao, "capped": self.capped,
                "work_day": self.work_day.isoformat(), "period_end": self.period_end,
                "earned_at": self.earned_at, "due_at": self.due_at, "earn_at": self.earn_at, "archived_rail": self.archived_rail,
                "price_ceiling": None if self.price_ceiling is None else self.price_ceiling.to_dict(),
                "gross_rao": self.gross_rao, "offset_rao": self.offset_rao}


@dataclass(frozen=True, slots=True)
class Ledger:
    """Every obligation of the archives given, and what could not be turned into
    one (``anomalies``: each a dict with a ``kind``)."""

    obligations: tuple[Obligation, ...]
    anomalies: tuple[Mapping, ...] = ()
    # Every archive's settled shares after the period's budget, valued or not: (task id, entry period,
    # hotkey, pool share). What the weights pay, independent of any rate (``reconcile``).
    shares: tuple[tuple[str, int, str, float], ...] = ()
    # Every obligation a contract debt was taken from, with ``gross_rao`` and ``offset_rao``: ``amount_rao`` is
    # what is left, 0 for one dropped from ``obligations``.
    offsets: tuple[Obligation, ...] = ()
    # Each contract order with no valid closing read -> why all its collector-rail obligations are held
    # (``CLOSING_MISSING``, ``CLOSING_UNREADABLE``). The pass and the watch hold them by this one rule.
    contract_holds: Mapping[str, str] = field(default_factory=dict)
    # Tasks with an archive that its own budget and cap allow more than the task's pay ceiling does, and that
    # settled more: under a higher ceiling it would owe more, be it by a rao (no tolerance here).
    cut_tasks: frozenset[str] = frozenset()

    def visible_at(self, now: float) -> list[Obligation]:
        """The obligations already earned at ``now``."""
        return [o for o in self.obligations if o.earned_at <= now]


@dataclass(frozen=True, slots=True)
class PendingWork:
    """Work that ended and is not settled: it owes nothing yet, is never due, and
    is never cancelled. ``work_period`` is None when only the job is known (work
    accepted and not audited); ``since`` is when it became pending (the period's
    end, or the oldest undecided arrival), None when unknown."""

    job_id: str
    reason: str
    task_id: str | None = None
    work_period: int | None = None
    since: float | None = None
    verified_tokens: int | None = None
    submissions_awaiting: int | None = None
    # At most this much alpha at the order's ceiling (an upper bound, never an obligation).
    ceiling_alpha: float | None = None
    held: str | None = None

    def age_at(self, now: float) -> float | None:
        return None if self.since is None else max(0.0, float(now) - float(self.since))

    def escalate_at(self, now: float, terms: PayTerms) -> bool | None:
        age = self.age_at(now)
        return None if age is None else age > terms.escalate_after_seconds

    def to_dict(self, now: float, terms: PayTerms) -> dict:
        return {"job_id": self.job_id, "task_id": self.task_id, "reason": self.reason,
                "work_period": self.work_period,
                "work_day": None if self.work_period is None else work_day(self.work_period).isoformat(),
                "since": self.since, "age_seconds": self.age_at(now),
                "escalate": self.escalate_at(now, terms), "verified_tokens": self.verified_tokens,
                "submissions_awaiting": self.submissions_awaiting, "ceiling_alpha": self.ceiling_alpha,
                "held": self.held}


# -- identity and amounts ---------------------------------------------------------------------------------------


def obligation_id(task_id: str, work_period: int, hotkey: str, unit_type: str, origin_entry: int) -> str:
    """The id of one obligation: a SHA-256 of its order, period, hotkey, unit
    type and its archive's origin entry. Intrinsic to the archive, so it is the
    same across runs, processes and machines, and whichever other archives of
    the period are present."""
    if unit_type not in UNIT_TYPES:
        raise ValueError(f"unknown unit type {unit_type!r}")
    if isinstance(origin_entry, bool) or not isinstance(origin_entry, int) or origin_entry < 0:
        raise ValueError(f"origin_entry must be a whole number >= 0, got {origin_entry!r}")
    return canonical_sha256([OBLIGATION_ID_SCHEMA, str(task_id), int(work_period), str(hotkey), unit_type,
                             origin_entry])


def amount_rao(pool_share, alpha_per_share) -> int:
    """``pool_share`` x ``alpha_per_share`` in whole rao, rounded down. Exact:
    the binary floats are multiplied as the rationals they are, so the same
    inputs give the same rao on every machine."""
    share, rate = _fraction(pool_share, "pool share"), _fraction(alpha_per_share, "alpha per share")
    return math.floor(share * rate * RAO_PER_ALPHA)


def unit_type_of(document: Mapping) -> str:
    """What an archive's obligations pay for, from how it was priced."""
    if document.get("schema") == RL_ARCHIVE_SCHEMA or document.get("mechanism") == RL_MECHANISM:
        return UNIT_RL_ROLLOUTS
    if document.get("max_price_input_per_token") is not None:
        return UNIT_OUTPUT_AND_PROMPT_TOKENS
    if document.get("max_price_per_token") is not None:
        return UNIT_OUTPUT_TOKENS
    return UNIT_PERIOD_SHARE


def settled_under(document: Mapping, ceiling: Ceiling) -> bool:
    """Whether an archive records the prices of ``ceiling``: its output price, and its input price.

    An archive records an input price only when its period priced prompt tokens. Under a fixed ceiling
    that is every period, so an archive with none and a ceiling that declares one do not match, nor
    the reverse. A job priced by auction never prices them (``corpus_period_settlement``): under an
    auction's ceiling an archive that records none matches whatever input price the ceiling declares;
    one that records an input price must still record the ceiling's."""
    try:
        price = _optional_float(document.get("max_price_per_token"))
        paid_input = _optional_float(document.get("max_price_input_per_token"))
    except (TypeError, ValueError):
        return False
    if price is None or ceiling.max_price_pool_share_per_token != price:
        return False
    declared_input = ceiling.max_price_input_pool_share_per_token
    if paid_input is None:
        return declared_input is None or ceiling.pricing == PRICING_AUCTION
    return declared_input is not None and declared_input == paid_input


def valued_under(document: Mapping, ceilings: Sequence[Ceiling],
                 policy: RatePolicy) -> tuple[float | None, str, Ceiling | None]:
    """The miner alpha per period an archive's shares convert at, where it came from, and the
    ceiling it is the rate of (None for a rate given or read on the chain, and for no rate). A
    frozen rate is the rate of a ceiling whose prices the archive records, both of them
    (``settled_under``): an archive at a ceiling's output price and another input price was not
    settled under it, and is unvalued unless a fallback is allowed. An RL archive is valued so only
    when it also records how its order was priced (``RL_PRICED``); a legacy one, with no price, is not,
    and never at the order's latest ceiling."""
    if policy.mode == RATE_FIXED:
        return float(policy.alpha_per_period), RATE_FIXED, None
    if policy.mode == RATE_CHAIN:
        return float(policy.alpha_per_period), RATE_CHAIN, None
    rl = unit_type_of(document) == UNIT_RL_ROLLOUTS
    if document.get("max_price_per_token") is not None and (not rl or document.get("pricing") in RL_PRICED):
        same = [c for c in ceilings if settled_under(document, c)]
        if same:
            ceiling = _latest(same)
            return float(ceiling.miner_alpha_per_period), RATE_FROZEN, ceiling
    # Never RL: its shares came from lease prices, not from any one ceiling.
    if FALLBACK_LATEST in policy.fallbacks and ceilings and not rl:
        ceiling = _latest(ceilings)
        return float(ceiling.miner_alpha_per_period), RATE_FROZEN_LATEST, ceiling
    if FALLBACK_CHAIN in policy.fallbacks and policy.alpha_per_period is not None:
        return float(policy.alpha_per_period), RATE_CHAIN, None
    return None, "unvalued", None


# -- the pay calendar -------------------------------------------------------------------------------------------


def utc_day(t: float) -> date:
    return datetime.fromtimestamp(float(t), tz=timezone.utc).date()


def day_start(day: date) -> float:
    return datetime(day.year, day.month, day.day, tzinfo=timezone.utc).timestamp()


def work_day(work_period: int, genesis: float = cp.PERIOD_EPOCH) -> date:
    """The UTC day a period of work ended in: the day holding its last instant."""
    end = cp.period_end(int(work_period), genesis)
    day = utc_day(end)
    return day - timedelta(days=1) if day_start(day) == end else day


def pay_instant(day: date, terms: PayTerms) -> float:
    """When the pass of ``day`` runs."""
    return day_start(day) + terms.pay_at_seconds


def pass_day(t: float, terms: PayTerms) -> date:
    """The day of the last pass at or before ``t``."""
    day = utc_day(t)
    return day if pay_instant(day, terms) <= t else day - timedelta(days=1)


def next_pass(t: float, terms: PayTerms) -> float:
    """The first pass at or after ``t``."""
    day = utc_day(t)
    at = pay_instant(day, terms)
    return at if at >= t else pay_instant(day + timedelta(days=1), terms)


def due_at(day: date, earned_at: float, terms: PayTerms) -> float:
    """The pass that pays an obligation of work ``day`` settled at ``earned_at``:
    the pass of day + lag, or the first pass after a later settlement."""
    return max(pay_instant(day + timedelta(days=terms.lag_days), terms),
               next_pass(float(earned_at) + float(terms.hold_seconds), terms))


def state_at(obligation: Obligation, now: float) -> str | None:
    """``earned`` while its work day is open, ``held`` from then until its pass,
    ``due`` from its pass on; None before it was earned. Never past ``due``."""
    if now < obligation.earned_at:
        return None
    if now >= obligation.due_at:
        return DUE
    if now >= max(obligation.earned_at, day_start(obligation.work_day + timedelta(days=1))):
        return HELD
    return EARNED


# -- building the ledger ----------------------------------------------------------------------------------------


def archive_parts(archives: Iterable[ArchiveRef]) -> list[tuple[ArchiveRef, int]]:
    """Each archive with its part in its work period, oldest first. An archive
    another one of the same work period replaces (that one names it in
    ``replaces_entry_period`` from an earlier entry) is left out, as the weight
    setter leaves it out; the one replacing it takes its place in the order."""
    by_work: dict[tuple[str, int], list[ArchiveRef]] = defaultdict(list)
    seen: set[tuple[str, int, int]] = set()
    for ref in archives:
        key = (str(ref.task_id), int(ref.work_period), int(ref.entry_period))
        if key in seen:
            continue  # one archive per key (the store refuses a second document under one)
        seen.add(key)
        by_work[key[:2]].append(ref)
    out: list[tuple[ArchiveRef, int]] = []
    for key in sorted(by_work):
        group = by_work[key]
        entries = {int(ref.entry_period) for ref in group}
        hidden = set()
        for ref in group:
            moved = _replaced_entry(ref)
            if moved is not None and moved in entries and int(ref.entry_period) < moved:
                hidden.add(moved)
        kept = [ref for ref in group if int(ref.entry_period) not in hidden]
        kept.sort(key=lambda ref: (origin_entry(ref), int(ref.entry_period)))
        out.extend((ref, part) for part, ref in enumerate(kept))
    return out


def build_ledger(archives: Iterable[ArchiveRef], *, ceilings: Mapping[str, Sequence[Ceiling]] | None = None,
                 rates: RatePolicy = RatePolicy(), terms: PayTerms = PayTerms(),
                 pay_ceilings: Mapping[str, float] | None = None,
                 order_budgets_rao: Mapping[str, int] | None = None,
                 genesis: float = cp.PERIOD_EPOCH, closings: Mapping[str, Closing] | None = None,
                 rails: Mapping[str, int] | None = None, contracts: Iterable[str] = (),
                 unreadable: Iterable[str] = ()) -> Ledger:
    """Every obligation of ``archives``.

    ``ceilings``: each order's price ceilings (its frozen rates), by task id.
    ``pay_ceilings``: each task's ``cp.pay_ceiling`` (the most one archive may
    pay, the weight setter's bound), when known. ``order_budgets_rao``: a budget
    for a whole order, in rao, spent in settlement order (the part that crosses
    it pro rata); it bounds the order only when ``archives`` hold its whole
    history. An archive whose rewards are not finite non-negative numbers, or
    that cannot be valued, gives no obligation and is reported in
    ``anomalies``; its shares still count in ``shares``.

    ``closings``: ended contract tasks' closing documents, by task id, as
    read at the time the ledger is built for (closed by then); each residual
    debt is taken from the hotkey's obligations of that task on the collector
    rail (``rails``: each task's first collector period; None takes nothing),
    after any order budget (``_offset_contract_debts``). ``contracts``: the
    contract tasks; one with no closing in ``closings`` is held whole
    (``contract_holds``): ``unreadable`` names those whose closing is there but
    cannot be parsed."""
    ceilings = ceilings or {}
    pay_ceilings = pay_ceilings or {}
    budgets = {str(task): int(rao) for task, rao in (order_budgets_rao or {}).items()}
    for task, rao in budgets.items():
        if rao < 0:
            raise ValueError(f"the order budget of {task!r} is negative")
    anomalies: list[dict] = []
    shares: list[tuple[str, int, str, float]] = []
    valued: list[dict] = []
    cut: set[str] = set()
    spent_share: dict[tuple[str, int], Fraction] = defaultdict(Fraction)
    for ref, part in archive_parts(archives):
        task, doc = str(ref.task_id), ref.document
        where = {"task_id": task, "work_period": int(ref.work_period), "entry_period": int(ref.entry_period)}
        try:
            rewards = _rewards(doc)
            bound, own = _archive_bound(doc, pay_ceilings.get(task)), _archive_bound(doc, None)
        except ValueError as exc:
            anomalies.append({"kind": "invalid_archive", **where, "detail": str(exc)})
            continue
        if not rewards:
            continue
        if doc.get("task_id") not in (None, task):
            anomalies.append({"kind": "task_id_mismatch", **where, "body_task_id": doc.get("task_id")})
        settled = sum(rewards.values(), Fraction(0))
        paid = rewards
        capped = None
        if bound is not None:
            room = max(Fraction(0), bound - spent_share[(task, ref.work_period)])
            if settled > room:
                # Held to the budget exactly, so no obligation ever owes past it. Float sums
                # of shares that make up the budget exceed it by an ulp (exact arithmetic sees
                # it): only an excess past that slack is a cut worth reporting.
                scale = room / settled if settled > 0 else Fraction(0)
                paid = {hotkey: share * scale for hotkey, share in rewards.items()}
                if own is None or bound < own:
                    cut.add(task)
                if settled > room * (1 + FLOAT_SLACK):
                    capped = CAPPED_PERIOD_BUDGET
                    anomalies.append({"kind": "over_period_budget", **where, "part": part,
                                      "settled_pool_share": float(settled), "room_pool_share": float(room)})
        spent_share[(task, ref.work_period)] += sum(paid.values(), Fraction(0))
        shares.extend((task, int(ref.entry_period), hotkey, float(share)) for hotkey, share in sorted(paid.items()))
        unit = unit_type_of(doc)
        rate, source, ceiling = valued_under(doc, ceilings.get(task, ()), rates)
        if rate is None:
            anomalies.append({"kind": "unvalued", **where, "pool_share": float(sum(paid.values(), Fraction(0))),
                              "detail": "no ceiling matches its prices (output and input), and no fallback was "
                                        "allowed"})
            continue
        if source not in (RATE_FROZEN, RATE_FIXED) and rates.mode == RATE_FROZEN:
            anomalies.append({"kind": "valued_by_fallback", **where, "rate_source": source})
        valued.append({"ref": ref, "part": part, "origin": origin_entry(ref), "unit": unit, "rate": rate,
                       "source": source, "ceiling": ceiling, "paid": paid, "rewards": rewards, "capped": capped,
                       "amounts": {hotkey: amount_rao(share, rate) for hotkey, share in paid.items()},
                       "earned": (float(ref.settled_at) if ref.settled_at is not None
                                  # Unknown: the entry period's start, which a settlement always precedes.
                                  else cp.period_end(int(ref.entry_period) - 1, genesis))})
    # An order's budget, spent in settlement order: what settles later never takes budget from what came first.
    for task, budget in budgets.items():
        left = budget
        for row in sorted((r for r in valued if str(r["ref"].task_id) == task),
                          key=lambda r: (r["earned"], int(r["ref"].work_period), r["origin"])):
            total = sum(row["amounts"].values())
            if total > left:
                row["amounts"] = {hotkey: amount * left // total for hotkey, amount in row["amounts"].items()}
                row["capped"] = CAPPED_ORDER_BUDGET
            left = max(0, left - sum(row["amounts"].values()))
    obligations: list[Obligation] = []
    # When each obligation's archive was written (``ArchiveRef.settled_at``), by position in ``obligations``.
    written: list[float | None] = []
    for row in valued:
        ref, task = row["ref"], str(row["ref"].task_id)
        where = {"task_id": task, "work_period": int(ref.work_period), "entry_period": int(ref.entry_period),
                 "part": row["part"]}
        # Old archives rely on the immutable task registration and its first collector period.
        # An explicit contradictory identity or malformed rail cannot attest a transfer.
        archived_rail = ref.document.get("payout_rail")
        if (ref.document.get("task_id") not in (None, task)
                or ref.document.get("work_period") not in (None, ref.work_period)
                or ("payout_rail" in ref.document and archived_rail not in ("native", "collector"))):
            archived_rail = "unknown"
        day = work_day(ref.work_period, genesis)
        due = due_at(day, row["earned"], terms)
        units = _units(ref.document, row["rewards"], ceilings.get(task, ()), row["unit"])
        unpaid: dict[str, int] = defaultdict(int)
        for hotkey in sorted(row["paid"]):
            amount = row["amounts"][hotkey]
            if amount <= 0:
                # Why nothing is owed: the period's budget was spent by an earlier part, an order's budget
                # ran out, or the share is under one rao.
                reason = ("period_budget_spent" if row["paid"][hotkey] == 0
                          else "order_budget_spent" if row["capped"] == CAPPED_ORDER_BUDGET else "under_one_rao")
                unpaid[reason] += 1
                continue
            obligations.append(Obligation(
                obligation_id=obligation_id(task, ref.work_period, hotkey, row["unit"], row["origin"]),
                task_id=task, job_id=_optional_str(ref.document.get("job_id")), work_period=int(ref.work_period),
                entry_period=int(ref.entry_period), part=row["part"], origin_entry=row["origin"], hotkey=hotkey,
                unit_type=row["unit"], units=None if units is None else units.get(hotkey),
                pool_share=float(row["paid"][hotkey]), alpha_per_share=float(row["rate"]),
                rate_source=row["source"], amount_rao=amount, capped=row["capped"], work_day=day,
                period_end=cp.period_end(int(ref.work_period), genesis), earned_at=row["earned"], due_at=due,
                earn_at=cp.period_end(int(ref.work_period), genesis), archived_rail=archived_rail,
                price_ceiling=row["ceiling"]))
            written.append(None if ref.settled_at is None else float(ref.settled_at))
        for reason, count in sorted(unpaid.items()):
            anomalies.append({"kind": reason, **where, "hotkeys": count})
    offsets: list[Obligation] = []
    if closings and rails is not None:
        obligations, offsets = _offset_contract_debts(obligations, written, closings, rails, anomalies)
    return Ledger(obligations=tuple(obligations), anomalies=tuple(anomalies), shares=tuple(shares),
                  offsets=tuple(offsets),
                  contract_holds=contract_holds(contracts, closings=closings or {}, unreadable=unreadable),
                  cut_tasks=frozenset(cut))


def contract_holds(contracts: Iterable[str], *, closings: Mapping[str, Closing],
                   unreadable: Iterable[str] = ()) -> dict[str, str]:
    """Each contract task with no valid closing in ``closings`` -> why all its collector-rail obligations are
    held: ``CLOSING_UNREADABLE`` when its closing is there but cannot be parsed (``unreadable``), else
    ``CLOSING_MISSING``. A closing absent or unreadable holds that task only.

    Held whole, whatever is already due: its residual debt can then be taken from any of its obligations, none
    paid before (``_offset_contract_debts``)."""
    bad = {str(task) for task in unreadable}
    return {task: CLOSING_UNREADABLE if task in bad else CLOSING_MISSING
            for task in sorted({str(task) for task in contracts}) if task not in closings}


def _offset_contract_debts(obligations: list[Obligation], written: list[float | None],
                           closings: Mapping[str, Closing], rails: Mapping[str, int],
                           anomalies: list[dict]) -> tuple[list[Obligation], list[Obligation]]:
    """Each closing's residual debts, taken from the hotkey's collector-rail obligations of the task in archives
    written by the time it closed, oldest first, up to ``MAX_TASK_SHARE`` of its pool share in those same
    archives. Until the closing is read, every one of them is held (``contract_holds``): none was paid, whatever
    its due time. An archive written after the closing is neither offset nor counted: what was taken from the
    others never moves once they are paid. What is taken stays unpaid; an obligation left with nothing is
    dropped. Returns (the obligations left, every one offset)."""
    out: list[Obligation | None] = list(obligations)
    offsets: list[Obligation] = []
    for task in sorted(closings):
        closing, first = closings[task], rails.get(task)
        closed_at = float(closing.closed_at)
        for hotkey in sorted(closing.residual):
            debt = _fraction(closing.residual[hotkey], f"the residual debt of {hotkey}")
            if debt <= 0:
                continue
            mine = [i for i, o in enumerate(out)
                    if o is not None and first is not None and o.task_id == task and o.hotkey == hotkey
                    and o.work_period >= int(first) and (written[i] is None or written[i] <= closed_at)]
            earned = sum((Fraction(out[i].pool_share) for i in mine), Fraction(0))
            budget = min(debt, Fraction(MAX_TASK_SHARE) * earned)
            open_ = sorted(mine, key=lambda i: (out[i].due_at, -math.inf if written[i] is None else written[i],
                                                out[i].work_period, out[i].origin_entry, out[i].part))
            rate = out[open_[0]].alpha_per_share if open_ else out[mine[0]].alpha_per_share if mine else None
            # The budget is spent in pool share, each obligation cut at its own rate: exact whatever the rates.
            left, taken, cut_count, dropped = budget, 0, 0, 0
            for i in open_:
                o = out[i]
                o_rate = _fraction(o.alpha_per_share, "alpha per share")
                cut = min(o.amount_rao, amount_rao(left, o_rate))
                if cut <= 0:
                    continue
                left -= Fraction(cut, RAO_PER_ALPHA) / o_rate
                taken += cut
                cut_count += 1
                offsets.append(replace(o, gross_rao=o.amount_rao, offset_rao=cut, amount_rao=o.amount_rao - cut))
                if cut == o.amount_rao:
                    out[i] = None
                    dropped += 1
                else:
                    out[i] = offsets[-1]
            if taken:
                anomalies.append({"kind": "contract_offset", "task_id": task, "hotkey": hotkey,
                                  "obligations": cut_count, "offset_rao": taken, "dropped": dropped})
            if budget < debt or (rate is not None and amount_rao(left, rate) > 0):
                anomalies.append({"kind": "contract_offset_short", "task_id": task, "hotkey": hotkey,
                                  "debt_rao": None if rate is None else amount_rao(debt, rate),
                                  "taken_rao": taken, "debt_pool_share": float(debt)})
    return [o for o in out if o is not None], offsets


def pending_from_archives(archives: Iterable[ArchiveRef], now: float,
                          genesis: float = cp.PERIOD_EPOCH) -> list[PendingWork]:
    """The periods that had ended at ``now`` but were settled only after it
    (known in hindsight from when their archives were written)."""
    out = []
    for ref, _ in archive_parts(archives):
        end = cp.period_end(int(ref.work_period), genesis)
        if ref.settled_at is not None and end <= now < float(ref.settled_at):
            out.append(PendingWork(job_id=str(ref.document.get("job_id") or ref.task_id), reason="settled_later",
                                   task_id=str(ref.task_id), work_period=int(ref.work_period), since=end))
    return out


def by_hotkey(obligations: Iterable[Obligation]) -> dict[str, int]:
    """Rao owed per hotkey."""
    totals: dict[str, int] = defaultdict(int)
    for obligation in obligations:
        totals[obligation.hotkey] += obligation.amount_rao
    return dict(sorted(totals.items()))


# -- helpers ----------------------------------------------------------------------------------------------------


def _clock_of(seconds: int) -> str:
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def _optional_float(value) -> float | None:
    return None if value is None else float(value)


def _optional_str(value) -> str | None:
    return None if value is None else str(value)


def _fraction(value, name: str) -> Fraction:
    if isinstance(value, Fraction):
        number = value
    elif isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    else:
        number = Fraction(value)
    if number < 0:
        raise ValueError(f"{name} must not be negative, got {value!r}")
    return number


def _latest(ceilings: Sequence[Ceiling]) -> Ceiling:
    """The ceiling set last (one without a time counts as the oldest)."""
    return max(enumerate(ceilings), key=lambda pair: (pair[1].set_at is not None, pair[1].set_at or 0.0,
                                                       pair[0]))[1]


def _rewards(document: Mapping) -> dict[str, Fraction]:
    raw = document.get("rewards_by_hotkey") or {}
    if not isinstance(raw, Mapping):
        raise ValueError("rewards_by_hotkey is not a map")
    rewards = {}
    for hotkey, value in raw.items():
        if not isinstance(hotkey, str) or not hotkey:
            raise ValueError(f"a hotkey must be a non-empty string, got {hotkey!r}")
        share = _fraction(value, f"the reward of {hotkey}")
        if share > 0:
            rewards[hotkey] = share
    return rewards


# The first entry period whose per-base market archives are paid their leases' prices. Earlier ones keep the bound
# their batches were announced at: the watch recomputes a paid batch to the rao.
BID_PAID_FROM_ENTRY = 24_329


def _pays_its_bids(document: Mapping) -> bool:
    """Whether the settler paid each lease its own price (``CorpusPeriodSettler.pays_as_bid``): a contract, or a
    per-base market order. The latter carries no mark: its budget is past its cap, which min(cap, price x units)
    never is."""
    if document.get("payout_rail") != "collector":
        return False
    if document.get("pricing") == "contract":
        return True
    budget, cap = document.get("budget"), document.get("cap")
    return (document.get("pricing") is None and budget is not None and cap is not None
            and int(document.get("entry_period") or 0) >= BID_PAID_FROM_ENTRY
            and _fraction(budget, "the archive's budget") > _fraction(cap, "the archive's cap") > 0)


def _archive_bound(document: Mapping, pay_ceiling: float | None) -> Fraction | None:
    """The most an archive's work period may pay, in pool share: its budget (the
    settler's min(cap, price x units)) and the weight setter's bound
    (``cp.archive_bound``: its cap, never past the task's pay ceiling). An archive that pays its leases'
    prices (``_pays_its_bids``): its budget alone (price x units)."""
    bounds = []
    if document.get("budget") is not None:
        bounds.append(_fraction(document["budget"], "the archive's budget"))
    if _pays_its_bids(document):
        # Paid by the collector at its leases' prices: its budget (ceiling x tokens) alone bounds it, not the cap.
        return min(bounds) if bounds else None
    recorded = document.get("cap")
    if recorded is not None:
        _fraction(recorded, "the archive's cap")
    bound = cp.archive_bound(recorded, pay_ceiling)
    if bound is not None:
        bounds.append(_fraction(float(bound), "the archive's cap"))
    return min(bounds) if bounds else None


def _replaced_entry(ref: ArchiveRef) -> int | None:
    moved = ref.document.get("replaces_entry_period")
    return None if moved is None else int(moved)


def origin_entry(ref: ArchiveRef) -> int:
    """The entry an archive was first settled under: kept through requeues
    (``origin_entry_period``, else the ``replaces_entry_period`` of a single
    move), else its own entry."""
    origin = ref.document.get("origin_entry_period")
    if origin is not None:
        return int(origin)
    moved = _replaced_entry(ref)
    return int(ref.entry_period) if moved is None else moved


def _units(document: Mapping, rewards: Mapping[str, Fraction], ceilings: Sequence[Ceiling],
           unit: str) -> dict[str, int] | None:
    """Each hotkey's verified output tokens, where the archive tells them: on a
    fixed ceiling over output tokens alone, the settler splits the period by
    tokens, so a hotkey's tokens are the archive's tokens x its share of the
    rewards. Elsewhere (an auction, an input price, RL, or pricing unknown) the
    archive keeps no such split: None."""
    if unit != UNIT_OUTPUT_TOKENS or document.get("tokens") is None or not ceilings:
        return None
    price = float(document["max_price_per_token"])
    paid_under = [c for c in ceilings if c.max_price_pool_share_per_token == price]
    if not paid_under or any(c.pricing != PRICING_FIXED for c in paid_under):
        return None
    tokens = int(document["tokens"])
    total = sum(rewards.values(), Fraction(0))
    if tokens < 0 or total <= 0:
        return None
    return {hotkey: round(tokens * share / total) for hotkey, share in rewards.items()}


__all__ = ["ArchiveRef", "CAPPED_ORDER_BUDGET", "CAPPED_PERIOD_BUDGET", "Ceiling", "Closing", "DUE", "EARNED", "HELD",
    "Ledger", "Obligation", "PRICING_AUCTION", "PRICING_FIXED", "PayTerms", "PendingWork", "RAO_PER_ALPHA",
    "RATE_CHAIN", "RATE_FIXED", "RATE_FROZEN", "RATE_FROZEN_LATEST", "FALLBACKS", "FALLBACK_CHAIN", "FALLBACK_LATEST",
    "RatePolicy", "LEDGER_STATES", "MAX_TASK_SHARE", "CLOSING_MISSING", "CLOSING_UNREADABLE", "contract_holds",
    "STATES", "UNIT_OUTPUT_AND_PROMPT_TOKENS", "UNIT_OUTPUT_TOKENS", "UNIT_PERIOD_SHARE", "UNIT_RL_ROLLOUTS",
    "UNIT_TYPES", "amount_rao", "archive_parts", "build_ledger", "by_hotkey", "day_start", "due_at", "next_pass",
    "obligation_id", "origin_entry", "pass_day", "pay_instant", "pending_from_archives", "settled_under", "state_at",
    "unit_type_of", "utc_day", "valued_under", "work_day"]
