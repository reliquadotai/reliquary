"""The RL price auction (docs/design/2026-11-16-rl-auction.md): one ``corpus.token_auction.TokenAuction`` per env.

A task priced by auction (registry ``pricing: "auction"`` and a price ceiling, as an order) replaces the per-env
price multiplier (``rl_price``) and the per-hotkey quota (``rl_lease_quota``):

* **Offers per env.** A hotkey posts one offer per env (price per million matched tokens, capacity in groups in
  flight); envs differ in cost (an episode needs a sandbox), so each has its own market under the task's ceiling.
* **The budget keeps n checkpoints ahead.** An env's buffered groups should hold its next ``lag_target`` steps
  (``share x batch_groups x lag_target``). A lease yields a trainable group only when it comes back in zone, so
  the leases out are the groups missing divided by the env's measured yield: ``(target - buffered) / yield``. Every
  submitted lease frees its place at once, trained or not, so the leases keep turning over. No thermostat: the
  trainer's demand is known, and the yield is measured.
* **A lease's price** is the auction's: the higher of its holder's offer and the price of the moment (the offer
  under which 80 % of the env's recently delivered leases were won), never above the dearest offer given work.
* **A training order's limits** (``training_order``: ``deadline_at``, ``max_steps``, ``max_tokens``): once the
  deadline passes, the latest checkpoint reaches ``max_steps`` or consumed work covers ``max_tokens`` matched
  tokens, every env's budget is 0 and no lease goes out. Already issued leases and buffered work may still drain;
  admission closure is not final usage or trainer shutdown proof. A retired task stops issuing leases as well.
* **A lease not delivered** (expired, forfeited, refused for integrity) charges its price times the env's mean
  matched tokens per trained group, taken from the holder's next accruals on the env. Our failures charge nothing.

A task priced by contract (``pricing: "contract"``, docs/design/2026-11-27-order-contracts-design.md section 8)
gets one ``corpus.order_contracts.OrderContracts`` per env instead: one sealed window before the training, the same
miners until it ends, replacements from the waitlist on exit, a top-up only when every contract is at capacity and
the trainer waits. Its market is ``rl|<env>`` (no task id): standing offers, capacity and caps span the RL tasks of
an env. The debt cap is the hotkey's unsettled accruals on the task; the trainer down or a passing admission fence
is our outage.
"""
from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Mapping
from typing import Any

from reliquary.corpus.token_auction import (
    CONTRACT_WINDOW_PARAM, PRICING_AUCTION, PRICING_CONTRACT, PRICING_MODES, PRICING_PARAM, AuctionParams, Terms,
    TokenAuction, auction_params, contract_window_seconds, pricing_mode, state_path_for,
)

LAG_TARGET_PARAM = "rl_auction_lag_target"
TRAINING_ORDER_PARAM = "training_order"
LIMIT_KEYS = ("deadline_at", "max_steps", "max_tokens")
DEFAULT_LAG_TARGET = 2
MAX_LAG_TARGET = 16
# Before any trained group: the matched tokens an undelivered lease is charged at (``LedgerConfig`` default).
DEFAULT_GROUP_TOKENS = 16384
# The yield (share of an env's graded groups that train) the budget divides by: measured over the last
# YIELD_GROUPS, assumed PRIOR_YIELD until YIELD_MIN_GROUPS are graded, never under YIELD_FLOOR (a dry env would
# otherwise ask for unbounded leases; the trainer's max lag drops what waits too long anyway).
YIELD_GROUPS = 200
YIELD_MIN_GROUPS = 32
PRIOR_YIELD = 0.5
YIELD_FLOOR = 0.1
# The stops that end a training for good: a contract task ends its contracts on them. Any other stop (an admission
# fence, a pending ledger) passes, and counts as our outage meanwhile.
FINAL_STOPS = frozenset({"retired", "deadline", "max_steps", "max_tokens", "registry_retired", "registry_changed"})

logger = logging.getLogger(__name__)


def rl_auction_declared(params: Mapping | None) -> bool:
    return isinstance(params, Mapping) and params.get(PRICING_PARAM) in PRICING_MODES


def lag_target(params: Mapping | None) -> int:
    value = (params or {}).get(LAG_TARGET_PARAM, DEFAULT_LAG_TARGET)
    if isinstance(value, bool) or float(value) != int(float(value)) or not 1 <= int(float(value)) <= MAX_LAG_TARGET:
        raise ValueError(f"{LAG_TARGET_PARAM} must be an integer within [1, {MAX_LAG_TARGET}]")
    return int(float(value))


def env_budget(share: float, batch_groups: int, lag: int, buffered: int, trainable: float = 1.0) -> int:
    """Leases an env may have out: the groups its next ``lag`` steps train, less those already buffered, divided
    by the share of its leases that come back trainable (``trainable``, at least ``YIELD_FLOOR``)."""
    missing = math.ceil(float(share) * int(batch_groups) * int(lag)) - int(buffered)
    if missing <= 0:
        return 0
    return math.ceil(missing / max(YIELD_FLOOR, min(1.0, float(trainable))))


def auction_settings(params: Mapping, targets: Mapping[str, float], *, batch_groups: int) -> dict | None:
    """The registry params an RL auction reads (pricing, the ceiling and its emission, the lag target), checked;
    None when the task is not priced by auction or contract. ValueError on a bad declaration."""
    from reliquary.validator.corpus_periods import MAX_PRICE_PARAMS

    if not rl_auction_declared(params):
        if PRICING_PARAM in params:
            raise ValueError(f"unknown pricing {params[PRICING_PARAM]!r}")
        return None
    declared = auction_params(params)
    if declared is None:
        return None
    lag_target(params)
    if batch_groups < 1 or not targets:
        raise ValueError("an RL auction needs the trainer's batch and a target mix")
    return {k: params[k] for k in (PRICING_PARAM, LAG_TARGET_PARAM, TRAINING_ORDER_PARAM, CONTRACT_WINDOW_PARAM,
                                   *MAX_PRICE_PARAMS)
            if k in params}


class RlAuctions:
    """One auction (or, priced by contract, one ``OrderContracts``) per served env, its budget from the trainer's
    batch and its holdings from the lease book."""

    def __init__(self, params: AuctionParams, targets: Mapping[str, float], *, batch_groups: int, lag: int,
                 task_id: str, clock: Callable[[], float] = time.time,
                 mean_tokens: float = DEFAULT_GROUP_TOKENS, state_dir_job: Callable[[str], Any] = state_path_for,
                 pricing: str = PRICING_AUCTION, coldkey_of: Callable[[str], str | None] | None = None,
                 trainer_waiting: Callable[[], float] | None = None, standing=None,
                 window_seconds: int | None = None):
        total = sum(float(v) for v in targets.values())
        if not targets or total <= 0:
            raise ValueError("an RL auction needs a positive target mix")
        if pricing not in PRICING_MODES:
            raise ValueError(f"unknown pricing {pricing!r}")
        self.params = params
        self.pricing = pricing
        self.coldkey_of = coldkey_of
        self._db_path: str | None = None          # the book's file, read apart from its connection (``bind``)
        self.shares = {str(env): float(v) / total for env, v in targets.items()}
        self.batch_groups, self.lag = int(batch_groups), int(lag)
        self._book = None
        self.clock = clock
        self.limits: dict[str, float] = {}       # a training order's (``from_params``); none: never stops
        self.admission: Callable[[], str | None] | None = None
        self.retired = False                     # the task's registry entry is retired (``retire``)
        self.task_id = str(task_id)
        if pricing == PRICING_CONTRACT:
            from reliquary.corpus.contract_demand import RlDemand
            from reliquary.corpus.miner_standing import shared_standing
            from reliquary.corpus.order_contracts import OrderContracts

            self.standing = standing if standing is not None else shared_standing()
            waiting = trainer_waiting or (lambda: 0.0)
            self.auctions = {
                env: OrderContracts(params, kind="rl", job_id=f"rl-{task_id}-{env}", market=f"rl|{env}",
                                    demand=RlDemand(budget=lambda env=env: self._contract_budget(env),
                                                    trainer_waiting=waiting),
                                    standing=self.standing, coldkey_of=coldkey_of,
                                    window_seconds=(contract_window_seconds(None) if window_seconds is None
                                                    else int(window_seconds)),
                                    held_of=self._unsettled, holdings=lambda env=env: self._holdings(env),
                                    outage=self._outage, clock=clock, mean_tokens=mean_tokens,
                                    state_path=state_dir_job(f"rl-{task_id}-{env}"))
                for env in self.shares}
            return
        self.auctions: dict[str, TokenAuction] = {
            env: TokenAuction(params, clock=clock, mean_tokens=mean_tokens,
                              holdings=lambda env=env: self._holdings(env),
                              budget=lambda env=env: self.budget(env),
                              # Its own market: an RL env's cost (a sandbox, a context length) is not an order's.
                              market_name=f"rl|{task_id}|{env}", job_id=f"rl-{task_id}-{env}",
                              state_path=state_dir_job(f"rl-{task_id}-{env}"))
            for env in self.shares}

    @classmethod
    def from_params(cls, params: Mapping, targets: Mapping[str, float], *, batch_groups: int, task_id: str,
                    clock: Callable[[], float] = time.time,
                    coldkey_of: Callable[[str], str | None] | None = None,
                    trainer_waiting: Callable[[], float] | None = None) -> RlAuctions | None:
        """The auctions a task's registry params declare, or None (ValueError on a bad declaration). Priced by
        contract: ``coldkey_of`` names a hotkey's operator, ``trainer_waiting`` (``rl_trainer_waiting``) its demand's
        wait."""
        declared = auction_params(params)
        if declared is None:
            return None
        pricing = pricing_mode(params) or PRICING_AUCTION
        window = contract_window_seconds(params) if pricing == PRICING_CONTRACT else None
        out = cls(declared, targets, batch_groups=batch_groups, lag=lag_target(params), task_id=task_id,
                  clock=clock, pricing=pricing, coldkey_of=coldkey_of, trainer_waiting=trainer_waiting,
                  window_seconds=window)
        order = params.get(TRAINING_ORDER_PARAM)
        if isinstance(order, Mapping):
            out.limits = {k: order[k] for k in LIMIT_KEYS if order.get(k) is not None}
        return out

    def bind(self, book) -> None:
        """The lease book (its open leases and its buffered groups), once it is open."""
        self._book = book
        try:
            rows = book.db.execute("PRAGMA database_list").fetchall()
            self._db_path = next((str(r[2]) for r in rows if r[1] == "main" and r[2]), None)
        except Exception:
            self._db_path = None

    @property
    def contracts(self) -> bool:
        return self.pricing == PRICING_CONTRACT

    def _read(self, sql: str, args: tuple = ()) -> tuple | None:
        """One row of the book's file on a connection of its own (no lock: a contract calls this under its own)."""
        import sqlite3

        if self._db_path is None:
            return None
        try:
            con = sqlite3.connect(f"file:{self._db_path}?mode=ro", uri=True)
            try:
                return con.execute(sql, args).fetchone()
            finally:
                con.close()
        except sqlite3.Error as exc:
            logger.warning("rl contracts: the lease book read failed (%s: %s)", type(exc).__name__, exc)
            return None

    def _unsettled(self, hotkey: str) -> float | None:
        """A contract's debt cap (pool share): ``hotkey``'s accruals on this task not settled yet."""
        from reliquary.validator.rl_ledger import ACCRUED

        row = self._read("SELECT COALESCE(SUM(amount), 0) FROM rl_accruals WHERE hotkey=? AND status=?",
                         (hotkey, ACCRUED))
        return None if row is None else max(0.0, float(row[0] or 0.0))     # None: unknown, not 0

    def _trainer_dead(self) -> bool:
        """The trainer stopped taking batches (``rl_buffer.dead_intervals``' open piece)."""
        from reliquary.validator.rl_buffer import STARVATION_DEAD_GAP_S

        row = self._read("SELECT at FROM rl_trainer_poll WHERE id=0")
        return row is not None and float(self.clock()) - float(row[0]) > STARVATION_DEAD_GAP_S

    def _outage(self) -> bool:
        """Ours: the trainer down, or a stop that is not final (an admission fence, a pending ledger)."""
        if self._trainer_dead():
            return True
        reason = self.stopped()
        return reason is not None and reason not in FINAL_STOPS

    def _contract_budget(self, env: str) -> int:
        """A contract env's demand: the budget without a passing fence (a window that closes while the trainer
        starts still contracts the training's miners); 0 once the training is over."""
        reason = self.stopped()
        if reason in FINAL_STOPS:
            return 0
        return env_budget(self.shares[env], self.batch_groups, self.lag, self.buffered(env), self.trainable(env))

    def _end_contracts(self) -> None:
        from reliquary.corpus.order_contracts import ENDED

        if self.contracts:
            for contracts in self.auctions.values():
                if contracts.phase != ENDED:
                    contracts.end()

    def residual_debts_by_hotkey(self) -> dict[str, float] | None:
        """A contract task's debts not taken from its pay, per hotkey, in pool share, summed over its envs'
        contracts once they are ended (open exit claims resolved first): what its closing carries. None for a
        task priced by auction."""
        if not self.contracts:
            return None
        self._end_contracts()
        out: dict[str, float] = {}
        for contracts in self.auctions.values():
            for hotkey, debt in contracts.debt_by_hotkey().items():
                out[hotkey] = out.get(hotkey, 0.0) + float(debt)
        return out

    # -- reads of the lease book (the auction calls them before taking its own lock) --------------------------

    def _holdings(self, env: str) -> Mapping[str, int]:
        if self._book is None:
            return {}
        return self._book.open_by_hotkey(env)

    def buffered(self, env: str) -> int:
        if self._book is None:
            return 0
        with self._book.lock:
            return int(self._book._pending_by_env().get(env, 0))

    def trainable(self, env: str) -> float:
        """The share of the env's recent graded groups that train (in zone, not refused by the trainer)."""
        if self._book is None:
            return PRIOR_YIELD
        with self._book.lock:
            db = self._book.db
            if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='rl_groups'").fetchone():
                return PRIOR_YIELD
            rows = db.execute("SELECT verdict, training FROM rl_groups WHERE environment=? AND verdict!='rejected' "
                              "ORDER BY seq DESC LIMIT ?", (env, YIELD_GROUPS)).fetchall()
        if len(rows) < YIELD_MIN_GROUPS:
            return PRIOR_YIELD
        return sum(1 for verdict, training in rows if verdict == "in_zone" and training != "rejected") / len(rows)

    def paid_tokens(self) -> float:
        """Consumed matched tokens, before penalties or forfeiture; first scans at their gross reference share."""
        if self._book is None:
            return 0.0
        with self._book.lock:
            db = self._book.db
            if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='rl_accruals'").fetchone():
                return 0.0
            if db.execute("SELECT 1 FROM rl_accruals WHERE budget_tokens IS NULL LIMIT 1").fetchone():
                return math.inf                   # an old first scan has no recoverable gross usage
            row = db.execute("SELECT SUM(budget_tokens) FROM rl_accruals").fetchone()
        return float(row[0] or 0.0)

    def retire(self) -> None:
        """The task is retired (e.g. its order cancelled): no lease goes out any more, its contracts end."""
        self.retired = True
        self._end_contracts()

    def stopped(self) -> str | None:
        """A retirement, a reached order limit, or an admission fence preventing new leases. A final one ends the
        contracts of a task priced by contract."""
        reason = self._stopped()
        if reason in FINAL_STOPS:
            self._end_contracts()
        return reason

    def _stopped(self) -> str | None:
        if self.retired:
            return "retired"
        limits = self.limits
        if not limits:
            return self.admission() if self.admission is not None else None
        if self._book is not None:
            with self._book.lock:
                row = self._book.db.execute("SELECT value FROM rl_lease_meta WHERE key='training_limit_stop'").fetchone()
            if row is not None:
                return row[0]
        reason = None
        if "deadline_at" in limits and float(self.clock()) >= float(limits["deadline_at"]):
            reason = "deadline"
        elif "max_steps" in limits and self._book is not None:
            latest = self._book.latest_checkpoint
            if latest is not None and latest >= int(limits["max_steps"]):
                reason = "max_steps"
        if reason is None and "max_tokens" in limits:
            if self._book is not None:
                with self._book.lock:
                    db = self._book.db
                    if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='rl_events'").fetchone():
                        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='rl_pay_cursor'").fetchone():
                            return "ledger_pending"
                        cursor = db.execute("SELECT seq FROM rl_pay_cursor WHERE id=0").fetchone()
                        if cursor is None or db.execute("SELECT 1 FROM rl_events WHERE seq>? LIMIT 1", (cursor[0],)).fetchone():
                            return "ledger_pending"  # a stalled ingestion must not authorize more work
            if self.paid_tokens() >= float(limits["max_tokens"]):
                reason = "max_tokens"
        if reason is not None and self._book is not None:
            with self._book.transaction():
                self._book.db.execute("INSERT OR IGNORE INTO rl_lease_meta(key,value) VALUES('training_limit_stop',?)",
                                      (reason,))
        if reason is None and self.admission is not None:
            return self.admission()
        return reason

    def budget(self, env: str) -> int:
        if self.stopped() is not None:
            return 0
        return env_budget(self.shares[env], self.batch_groups, self.lag, self.buffered(env), self.trainable(env))

    # -- the lease book's calls -----------------------------------------------------------------------------

    def auction(self, env: str) -> TokenAuction:
        return self.auctions[env]

    def note_request(self, env: str, hotkey: str) -> None:
        if env in self.auctions:
            self.auctions[env].note_request(hotkey)

    def admit(self, env: str, hotkey: str) -> Terms | str:
        if self.contracts and self.stopped() is not None:
            # A window open, no contract or leaving it answers as such; else the fence holds a contract's leases.
            return self.auctions[env].contract_refusal(hotkey) or "allowance_full"
        return self.auctions[env].admit(hotkey)

    def unreserve(self, env: str, terms: Terms) -> None:
        self.auctions[env].unreserve(terms)

    def lease_seconds(self, env: str, hotkey: str, default: float, held: int = 0) -> float:
        return self.auctions[env].lease_seconds(hotkey, default, held)

    def delivered(self, env: str, hotkey: str, seconds: float, offer: float | None,
                  tokens: int | None = None) -> None:
        """A submitted lease (trained or not: a group out of zone is not the miner's fault)."""
        if self.contracts:
            # A contract's reliability counts tokens: the group's, else an env's default group.
            count = int(tokens) if tokens is not None and tokens > 0 else DEFAULT_GROUP_TOKENS
            self.auctions[env].observe_delivery(hotkey, seconds, offer, tokens=count)
            return
        # One group per lease: the merit order measures an env's speed in groups per lease-second.
        self.auctions[env].observe_delivery(hotkey, seconds, offer, tokens=1)

    def missed(self, env: str, hotkey: str, price: float | None) -> None:
        """An undelivered lease, charged in full (an RL lease has no partial use: a group is whole or nothing)."""
        self.auctions[env].lease_ended(hotkey, price, 1.0)

    # -- the ledger's calls ---------------------------------------------------------------------------------

    def trained_tokens(self, env: str, tokens: int) -> None:
        """A trained group's matched tokens: what an undelivered lease of the env is charged at."""
        if env in self.auctions and tokens > 0:
            self.auctions[env].observe_tokens(int(tokens))

    def take_debit(self, env: str, hotkey: str, value: float) -> float:
        if env not in self.auctions:
            return 0.0
        return self.auctions[env].take_debit(hotkey, value)

    # -- offers and views -----------------------------------------------------------------------------------

    def post_ask(self, env: str, hotkey: str, alpha_per_mtoken: float, capacity: int | None) -> str | None:
        if env not in self.auctions:
            return "environment_not_served"
        why = self.auctions[env].post_ask(hotkey, alpha_per_mtoken, capacity)
        if why is None:
            self.auctions[env].note_request(hotkey)   # an offer is posted to work: it counts as active at once
        return why

    def exit(self, env: str, hotkey: str) -> str | None:
        """``hotkey`` leaves its contract on ``env`` with notice (``OrderContracts.exit``); why not, else None."""
        if not self.contracts:
            return "not_contract_priced"
        if env not in self.auctions:
            return "environment_not_served"
        return self.auctions[env].exit(hotkey)

    def post_standing(self, env: str, hotkey: str, alpha_per_mtoken: float, capacity: int,
                      issued_at: float) -> str | None:
        """``hotkey``'s standing offer on the env's market ``rl|<env>`` (capacity 0 withdraws it): its bid in
        every contract window of the market it posts nothing in. ``stale_ask`` when not newer than the last."""
        from reliquary.corpus.miner_standing import operator_id

        if not self.contracts:
            return "not_contract_priced"
        if env not in self.auctions:
            return "environment_not_served"
        return self.standing.post_standing(hotkey, operator_id(hotkey, self.coldkey_of), f"rl|{env}",
                                           float(alpha_per_mtoken), int(capacity), issued_at=issued_at)

    def outstanding_debts_by_coldkey(self) -> dict:
        """A task priced by contract: its debts not taken from pay yet, per operator over its envs
        (``OrderContracts.outstanding_debts_by_coldkey``), each with the task id and its envs' job ids."""
        out: dict[str, dict] = {}
        if not self.contracts:
            return out
        for auction in self.auctions.values():
            for op, row in auction.outstanding_debts_by_coldkey().items():
                merged = out.setdefault(op, {"alpha": 0.0, "task_id": self.task_id, "job_ids": [], "hotkeys": [],
                                             "contracts": []})
                merged["alpha"] += row["alpha"]
                merged["job_ids"].append(row["job_id"])
                merged["hotkeys"] = sorted(set(merged["hotkeys"]) | set(row["hotkeys"]))
                merged["contracts"].extend(row["contracts"])
        return out

    def view(self, hotkey: str | None = None, *, own: bool = True) -> dict:
        """Per env, the public state; with ``hotkey``, its own (``own``: the caller proved it is ``hotkey``; else,
        priced by contract, only whether it holds a contract there and its state)."""
        out = {}
        for env, auction in self.auctions.items():
            view = auction.view(hotkey, own=own) if self.contracts else auction.view(hotkey)
            view.update(share=self.shares[env], buffered=self.buffered(env), trainable_share=self.trainable(env),
                        target_groups=math.ceil(self.shares[env] * self.batch_groups * self.lag))
            out[env] = view
        head = {"pricing": self.pricing} if self.contracts else {}
        return {**head, "lag_target": self.lag, "batch_groups": self.batch_groups, "environments": out,
                "stopped": self.stopped()}

    def allowance(self, hotkey: str) -> int:
        """The leases ``hotkey`` may hold now over every env (its allowances; held ones included). Asking counts
        as being active: a miner polls this before it requests, and an inactive hotkey is given no allowance."""
        for auction in self.auctions.values():
            auction.note_request(hotkey)
        return sum(int(auction.view(hotkey).get("allowance", 0)) for auction in self.auctions.values())

    def save(self) -> None:
        for auction in self.auctions.values():
            auction.save(force=True)


__all__ = ["DEFAULT_LAG_TARGET", "FINAL_STOPS", "auction_settings", "LAG_TARGET_PARAM", "RlAuctions", "env_budget",
           "lag_target", "rl_auction_declared"]
