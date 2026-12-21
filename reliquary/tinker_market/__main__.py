"""``python -m reliquary.tinker_market serve|mine``: a ``tinker:<base>`` market and its miners.

``serve`` runs the market of one task on the corpus pay path (``ledger.py``): miners admitted when registered on
``--netuid`` and not banned in the job's miners document, paid samples written as the job's verdicts, each closed
period settled by ``CorpusPeriodSettler`` into the task's period archive. ``--admit-all`` (the lab): every hotkey
admitted, nothing written or paid. ``mine`` runs one miner: a vLLM engine on the base model with multi-LoRA, the
wallet's hotkey signing its requests. ``gateway`` runs a Tinker order's gateway pod (``gateway_pod.py``).
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import logging
import os
import time
import uuid
from dataclasses import replace
from pathlib import Path

UPKEEP_EVERY_S = 10.0
SETTLE_EVERY_S = 60.0

logger = logging.getLogger("reliquary.tinker_market")


def is_managed_task(task) -> bool:
    """A managed LoRA RL order's task: its loop runs on ``lora-loops`` with the loop key."""
    from collections.abc import Mapping

    order = task.params.get("training_order") or {}
    return isinstance(order, Mapping) and isinstance(order.get("lora"), Mapping)


def managed_loop_secret(task, env) -> bytes | None:
    """The loop key secret for this task's market. A managed task without it stops here: its pod would get an
    empty key list and refuse to start, so every replacement would be rented for nothing."""
    from reliquary.lora_rl.keys import SECRET_ENV, loop_secret

    secret = loop_secret(env)                   # ValueError when too short
    if secret is None and is_managed_task(task):
        raise SystemExit(f"task {task.task_id} is a managed LoRA RL order but {SECRET_ENV} is unset")
    return secret


async def check_loop_runner(task, secret: bytes | None, get) -> str | None:
    """A managed task's secret against the one ``lora-loops`` publishes (its fingerprint): the mismatch, logged,
    or None. A mismatch makes the gateway refuse the loop key, and the loop gives up within minutes."""
    from reliquary.lora_rl.keys import runner_mismatch
    from reliquary.lora_rl.status import read_runner_status

    if not is_managed_task(task):
        return None
    try:
        status = await read_runner_status(get)
    except Exception as exc:  # noqa: BLE001 - a check, not a start condition
        logger.warning("tinker market: the loop runner's status is unreadable (%r)", exc)
        return None
    problem = runner_mismatch(status, secret)
    if problem is not None:
        logger.error("tinker market: %s: RELIQUARY_LORA_LOOP_KEY_SECRET differs between this market and "
                     "lora-loops; the loop of %s will be refused", problem, task.task_id)
    return problem


class Pay:
    """The corpus pay path of one task (``task.TinkerTask``): its job's record store, miners document and
    settler, kept in line with the registry entry by ``update``."""

    def __init__(self, task, *, records, archives, oldest_pending, clock=time.time,
                 loop_secret: bytes | None = None, settler_kw: dict | None = None) -> None:
        from reliquary.validator.corpus_miner_states import MinerStates
        from reliquary.validator.corpus_period_settlement import CorpusPeriodSettler

        self.task, self.job_id, self.records, self.clock = task, task.job_id, records, clock
        self.loop_secret = loop_secret
        self.miner_states = MinerStates(records, task.job_id, clock=clock)
        self.settler = CorpusPeriodSettler(task_id=task.task_id, job_id=task.job_id, cap=task.cap, records=records,
                                           archives=archives, oldest_pending=oldest_pending, clock=clock,
                                           max_price=task.max_price, **(settler_kw or {}))
        self.update(task)

    def update(self, task) -> None:
        """The entry as the registry reads now: cap, price ceiling, audit parameters, admission."""
        from reliquary.corpus.audit_policy import AuditParams
        from reliquary.validator.corpus_validator import ban_check

        self.task = task
        self.params = AuditParams.from_params(task.audit_params)
        self.is_banned = ban_check(self.miner_states, self.params, clock=self.clock)
        self.settler.set_cap(settle_cap(task))
        self.settler.set_max_price(task.max_price)

    async def refresh(self, read_registry) -> None:
        from reliquary.tinker_market.task import tinker_task

        entries, _ = await read_registry()
        entry = entries.get(self.task.task_id)
        if entry is None:
            logger.error("tinker market: task %s left the registry; the order stops", self.task.task_id)
            self.update(replace(self.task, active=False))
            return
        self.update(tinker_task(entry))

    def config(self) -> dict:
        """The gateway pod's start (``GET /rl/trainer/tinker/config``)."""
        task = self.task
        return {"task_id": task.task_id, "model_id": task.model_id, "model_revision": task.model_revision,
                "max_lora_rank": task.max_lora_rank, "eos_token_id": task.eos_token_id,
                "api_key_sha256s": self.api_key_sha256s()}

    def api_key_sha256s(self) -> list[str]:
        """The keys the market adds to its pod's gateway: a managed order's loop key digest, else none."""
        from collections.abc import Mapping

        from reliquary.lora_rl.keys import loop_key, loop_key_sha256

        order = self.task.params.get("training_order") or {}
        if not isinstance(order.get("lora"), Mapping):
            return []
        if self.loop_secret is None:
            # fails closed: a pod with no key refuses to start
            logger.error("tinker market: managed order %s but no loop key secret", self.task.task_id)
            return []
        return [loop_key_sha256(loop_key(self.loop_secret, self.task.task_id))]

    def view(self, *, open_: bool) -> dict:
        """The market's public view (``GET /rl/auction``, listed by the RL front): ``kind`` ``tinker``, its base
        model, whether it admits miners, and its price ceiling in alpha per million verified tokens. No env: an RL
        miner reading the list finds nothing it serves here."""
        task = self.task
        price = None
        if task.max_price is not None and task.emission is not None:
            price = float(task.max_price) * float(task.emission) * 1e6
        return {"kind": "tinker", "task_id": task.task_id,
                "model": {"id": task.model_id, "revision": task.model_revision}, "open": bool(open_),
                "max_lora_rank": task.max_lora_rank, "price_alpha_per_mtoken": price, "environments": {}}

    def stop_reason(self, now: float) -> str | None:
        """Why the order stopped for good, or None: retired, past its deadline, or its token limit verified (a
        paused admission is not a stop)."""
        task = self.task
        if not task.active:
            return "retired"
        if task.deadline_at is not None and now >= float(task.deadline_at):
            return "deadline"
        verified = int((self.settler.totals or {}).get("verified_tokens", 0))
        if task.max_tokens is not None and verified >= int(task.max_tokens):
            return "max_tokens"
        return None

    async def strike(self, hotkey: str, failure_id: str | None = None) -> None:
        """One confirmed failure (``audit_policy``): suspect, banned after ``ban_after_failures``. ``failure_id``
        (64 hex): a retry of the same failure counts once; None: a new failure per call."""
        from reliquary.corpus.audit_policy import after_confirmed_failure

        now = self.clock()
        # the miners document keys a failure by a 64-hex submission id
        failure = failure_id or hashlib.sha256(
            f"tinker-strike:{self.job_id}:{hotkey}:{uuid.uuid4()}".encode()).hexdigest()
        await self.miner_states.update(hotkey, lambda m: after_confirmed_failure(
            m, self.params, now, failure, received_at=now))
        logger.warning("tinker market: strike on %s", hotkey)



def settle_cap(task) -> float:
    """The cap the settler pays a period under. A retired order's cap is 0, but the periods it worked and has not
    settled yet (a late outbox) are owed at the cap it ran under: the registry keeps it (``cp.pay_ceiling``), and the
    weight setter bounds each archive by it too."""
    if task.active:
        return float(task.cap)
    from reliquary.validator import corpus_periods as cp

    return max(float(task.cap), float(cp.pay_ceiling(task.params) or 0.0))


def unmute_logs() -> None:
    """bittensor's default logging sets every other logger to CRITICAL when it loads: our upkeep and settlement
    errors went nowhere (2026-12-11). Called once bittensor is loaded."""
    for name, logger in list(logging.root.manager.loggerDict.items()):
        if isinstance(logger, logging.Logger) and (name == "reliquary" or name.startswith("reliquary.")):
            logger.setLevel(logging.NOTSET)
    logging.getLogger("reliquary").setLevel(logging.INFO)


def lab_gateway_auth():
    """The lab's gateway bearer: ``RELIQUARY_TINKER_MARKET_TOKEN`` (an order's market takes its pod's executor
    token instead, ``executor_trainer_auth``)."""
    import hmac

    token = os.environ["RELIQUARY_TINKER_MARKET_TOKEN"]

    async def auth(given: str) -> bool:
        return bool(token) and hmac.compare_digest(given, token)

    return auth


def routing_strike_mode() -> str:
    """``RELIQUARY_ROUTING_STRIKES``: ``enforce`` (default) or ``observe``. Read once at startup, logged."""
    mode = os.environ.get("RELIQUARY_ROUTING_STRIKES", "enforce").strip().lower() or "enforce"
    if mode not in ("enforce", "observe"):
        raise ValueError(f"RELIQUARY_ROUTING_STRIKES must be enforce or observe, got {mode!r}")
    logger.info("routing strikes: %s", mode)
    return mode


def observe_strikes(books) -> int:
    """Observe mode: each queued window strike is logged and counted, then dropped; nobody is struck."""
    seen = 0
    for book in books:
        if book is None:
            continue
        for hotkey, base, failure in book.strikes():
            logger.warning("routing strike observed (not applied): %s on %s, failure %s", hotkey, base, failure[:12])
            book.observe(failure)
            seen += 1
    return seen


def routing_strikes_observed(*books) -> int:
    return sum(book.observed() for book in books if book is not None)


def routing_books(family, shape, state: Path, *, clock, stopped_at=lambda job_id: None):
    """A replay base's reveal book and per-miner windows (None x 4 otherwise). A failing window, or an invalid
    reveal, queues its strike in the windows' own file; the market drains it (``strikes``/``struck``). A reveal
    that closes missed is not held against the miner only when its job's order had stopped (``stopped_at(job_id)``,
    when) before the reveal was asked: asked earlier, the miner knew the sequence was audited."""
    if shape is None:
        return None, None, None, None
    from reliquary.moe.reveals import RevealBook, sequence_key
    from reliquary.moe.windows import GroupWindows, MissWindows, failure_id

    audit = family.moe_audit
    groups = GroupWindows(state / "moe-groups.sqlite3", size=audit.group_size, threshold=audit.group_threshold,
                          min_cells=audit.group_min_rows * family.shape.num_layers,   # cells = rows x MoE layers
                          early_factor=audit.group_early_factor)
    misses = MissWindows(state / "moe-misses.sqlite3", size=16, limit=2)

    def on_outcome(hotkey: str, outcome: str, key: str) -> None:
        # called synchronously by the book; must not raise (a raising callback loses the outcome)
        if outcome != "revealed":
            logger.info("tinker market: routing reveal %s of %s: %s", key, hotkey, outcome)
        if outcome == "invalid":
            try:
                logger.warning("tinker market: confirmed failure of %s: invalid routing reveal %s", hotkey, key)
                misses.queue_strike(hotkey, family.id, failure_id("invalid", hotkey, family.id, key))
            except Exception:  # noqa: BLE001
                logger.exception("tinker market: strike for reveal %s of %s not queued", key, hotkey)
        if outcome == "missed":
            job_id, _, idx = key.rpartition("/")
            stop = stopped_at(job_id)
            asked = reveals.requested_at(job_id, int(idx)) if stop is not None else None
            if asked is not None and stop <= asked:
                return
        try:
            if misses.record(hotkey, family.id, outcome == "missed", ref=key):
                logger.warning("tinker market: confirmed failure of %s: missed routing reveals", hotkey)
        except Exception:  # noqa: BLE001
            logger.exception("tinker market: routing reveal outcome %s of %s not recorded", key, hotkey)

    layers = family.shape.num_layers

    def on_routing_stats(miner: str, job_id: str, index: int, cells_over: int, cells: int,
                         first_row: int | None = None) -> None:
        """One sequence's statistic over its rows ``first_row ..`` (``cells`` = rows x layers); with position
        bands it carries ``MoeAudit.group_allowance`` of those rows."""
        allowance = None
        if audit.group_bands and first_row is not None and cells % layers == 0:
            allowance = audit.group_allowance(first_row=first_row, rows=cells // layers, layers=layers)
        if groups.add(miner, family.id, cells_over, cells, sequence_key(job_id, index), allowance=allowance):
            logger.warning("tinker market: confirmed failure of %s: routing statistic over the group "
                           "threshold (window over %s / allowance %.1f)", miner, *groups.last_failure)

    reveals = RevealBook(state / "tinker-routing.sqlite3", base=family.id, shape=shape,
                         deadline_s=audit.reveal_deadline_s, on_outcome=on_outcome,
                         retention_s=audit.commitment_ttl_s, now=clock)
    return reveals, groups, misses, on_routing_stats


def build_market(args, *, gateway_auth, pay: Pay | None = None, registered=None, ledger=None,
                 read_registry=None, spend_put=None, checkpoints=None):
    """The app and its upkeep (sweep, outbox flush, settlement), from parsed ``serve`` args. Without ``pay`` (the
    lab) nothing is written or paid."""
    from fastapi import FastAPI

    from reliquary.models.registry import family_for_repo
    from reliquary.moe.routing import routing_shape
    from reliquary.tinker_market.jobs import JobBoard
    from reliquary.tinker_market.ledger import TinkerLedger
    from reliquary.tinker_market.routes import build_router

    from reliquary.tinker_market.store import JobStore

    state = Path(args.state_dir)
    state.mkdir(parents=True, exist_ok=True)
    store = JobStore(state / "tinker-jobs.sqlite3")
    lab_model = getattr(args, "lab_model", "") or ""
    family = family_for_repo(pay.task.model_id if pay is not None else lab_model)
    audit = family.moe_audit if family is not None else None
    shape = routing_shape(family) if family is not None else None
    board = JobBoard(vocab_size=args.vocab_size, lease_s=args.lease_s, store=store, routing_shape=shape,
                     **({"commitment_ttl_s": audit.commitment_ttl_s} if audit is not None else {}))
    observe = shape is not None and routing_strike_mode() == "observe"
    reveals, groups, misses, on_routing_stats = routing_books(
        family, shape, state, clock=pay.clock if pay is not None else time.time,
        stopped_at=lambda job_id: ledger.stopped_at() if stopped() else None)

    def note_alive() -> None:
        """Our liveness; a downtime gap also moves the pending reveal deadlines."""
        gap = board.note_alive()
        if reveals is not None:
            reveals.extend(gap)

    async def strike_pending() -> None:
        """Strike each queued confirmed failure, then drop it; one that fails stays queued for the next pass and
        the next one is tried. The lab strikes nobody. Observe mode only logs and counts them."""
        if observe:
            observe_strikes((groups, misses))
            return
        for book in (groups, misses):
            if book is None:
                continue
            for hotkey, _base, failure in book.strikes():
                if pay is not None:
                    try:
                        await pay.strike(hotkey, failure_id=failure)
                    except Exception:  # noqa: BLE001 - retried next pass
                        logger.exception("tinker market: strike on %s failed; retried", hotkey)
                        continue
                book.struck(failure)

    pricing = None
    if pay is not None:
        from reliquary.tinker_market.pricing import build_pricing

        pricing = build_pricing(pay.task.params, model_id=pay.task.model_id, task_id=pay.task.task_id,
                                state_dir=state, demand=board.demand, holdings=board.holdings)
        board.pricing = pricing
    ledger = ledger or TinkerLedger(state / "tinker-market.sqlite3")
    log = Path(args.verdicts) if args.verdicts else None
    spend = None
    if pay is not None and spend_put is not None:
        from reliquary.tinker_market.spend import TinkerSpendPublisher

        spend = TinkerSpendPublisher(lambda now: spend_summary(now), spend_put, task_id=pay.task.task_id)

    def stopped() -> bool:
        """The order stopped for good (recorded once: its spend summary's ``stopped_at``)."""
        if pay is None:
            lab_stop = getattr(args, "lab_stop_file", "") or ""
            if not lab_stop or not Path(lab_stop).exists():
                return False
            if ledger.stopped_at() is None:
                ledger.record_stop("lab")
            return True
        if ledger.stopped_at() is None:
            reason = pay.stop_reason(pay.clock())
            if reason is None:
                return False
            ledger.record_stop(reason)
            logger.info("tinker market: order %s stopped (%s)", pay.task.task_id, reason)
        return True

    def view() -> dict:
        if pay is None:
            lab = {"model": {"id": lab_model, "revision": args.lab_revision}} if lab_model else {}
            return {"kind": "tinker", "task_id": args.task_id, "open": True, "environments": {}} | lab
        out = pay.view(open_=pay.task.admitting and not stopped())
        return out if pricing is None else out | {"pricing": pricing.mode,
                                                 "auction": pricing.auction.view()}

    def config() -> dict:
        """The gateway pod's start: the task, and whether the order stopped for good (``stopped``; ``open``, in
        the market view, also goes false on a pause)."""
        if pay is not None:
            return pay.config() | {"stopped": stopped(), "stop_reason": ledger.stop_reason()}
        if not lab_model:
            return {}
        return {"task_id": args.task_id, "model_id": lab_model, "model_revision": args.lab_revision,
                "max_lora_rank": 32, "eos_token_id": None, "api_key_sha256s": [], "stopped": stopped(),
                "stop_reason": ledger.stop_reason()}

    stop_sent = {"done": False}

    async def stop_checkpoints() -> None:
        """Open the final-save window once, when the order first counts as stopped (``stop`` keeps the first
        ``stopped_at``, so a restart repeats it harmlessly)."""
        if checkpoints is None or stop_sent["done"] or not stopped():
            return
        await asyncio.to_thread(checkpoints.stop, ledger.stopped_at())
        stop_sent["done"] = True

    async def admit(hotkey: str):
        if pay is not None and (stopped() or not pay.task.admitting):
            return "order closed"
        if pay is not None and await pay.is_banned(hotkey):
            return "banned"
        if registered is None:
            return True
        why = await registered.reason(hotkey)
        return True if why is None else why

    async def on_verdicts(rows: list[dict]) -> dict:
        if log is not None:
            with log.open("a") as handle:
                for row in rows:
                    handle.write(json.dumps(row | {"received": time.time()}) + "\n")
        banned: set[str] = set()
        if pay is not None:
            for miner in ledger.miners_of(rows):
                if await pay.is_banned(miner):
                    banned.add(miner)
        counts, struck = ledger.intake(rows, forfeited=banned.__contains__,
                                       debit=pricing.take_debit if pricing is not None and pricing.applied else None)
        if pay is not None:
            for hotkey in struck:
                await pay.strike(hotkey)
        return counts

    async def upkeep() -> None:
        last_refresh = time.monotonic()
        while True:
            await asyncio.sleep(UPKEEP_EVERY_S)
            try:
                await stop_checkpoints()
            except Exception:  # noqa: BLE001 - must not hold back the sweep and the pay flush below
                logger.exception("tinker market checkpoint stop failed")
            try:
                await strike_pending()
            except Exception:  # noqa: BLE001 - retried next pass
                logger.exception("tinker market strike failed")
            try:
                if pay is not None and read_registry is not None and time.monotonic() - last_refresh >= 60:
                    last_refresh = time.monotonic()
                    await pay.refresh(read_registry)
                note_alive()
                board.sweep()
                if reveals is not None:
                    reveals.sweep()
                ledger.prune()
                if pay is not None:
                    await ledger.flush(pay.records, pay.job_id, pay.settler.observe)
            except Exception:  # noqa: BLE001 - the next pass retries; a stopped loop would stop pay
                logger.exception("tinker market upkeep failed")

    async def spend_summary(now: float) -> dict:
        from reliquary.tinker_market.spend import tinker_spend_summary
        from reliquary.validator.corpus_period_settlement import ADMISSION_SLACK_SECONDS

        state, _ = await pay.records.read_settlement(pay.job_id)
        stats = board.stats()
        final_saves = "none" if checkpoints is None else await asyncio.to_thread(checkpoints.final_state, now)
        return tinker_spend_summary(
            task_id=pay.task.task_id, max_price=float(pay.task.max_price or 0.0), emission=float(pay.task.emission or 0.0),
            state=state or {}, open_periods=pay.settler.open_periods, stopped_at=ledger.stopped_at(),
            settled_through=settled["through"], settle_margin_s=ADMISSION_SLACK_SECONDS,
            pending={"open_jobs": stats["queued"] + stats["leased"], "unwritten": ledger.unwritten()}, now=now,
            final_saves=final_saves)

    settled: dict = {"through": None}

    async def settle() -> None:
        """The corpus settler's pass, then the spend summary (after a settle, else at most every 5 min)."""
        from reliquary.validator import corpus_periods as cp
        from reliquary.validator.corpus_period_settlement import ADMISSION_SLACK_SECONDS

        while True:
            try:
                stopped()
                oldest = ledger.oldest_unwritten()
                window = await pay.settler.settle_once()
                if ledger.oldest_unwritten() == oldest:
                    settled["through"] = cp.closed_through(now=time.time(), oldest_pending=oldest,
                                                           genesis=cp.PERIOD_EPOCH, slack=ADMISSION_SLACK_SECONDS)
                if window is not None:
                    logger.info("tinker market %s settled period %d", pay.task.task_id, window)
                if spend is not None:
                    await spend.write(settled=window is not None)
            except Exception:  # noqa: BLE001 - retried next pass
                logger.exception("tinker market settlement failed; retrying")
            await asyncio.sleep(SETTLE_EVERY_S)

    @contextlib.asynccontextmanager
    async def lifespan(_app):
        note_alive()                            # the time since the last run, if any, is our downtime
        tasks = [asyncio.create_task(upkeep())]
        if pay is not None:
            tasks.append(asyncio.create_task(settle()))
        if registered is not None:
            await registered.refresh()
            unmute_logs()                       # the metagraph read loads bittensor's logging again
            tasks.append(asyncio.create_task(registered.refresh_forever()))
        try:
            yield
        finally:
            for task in tasks:
                task.cancel()
            ledger.close()
            store.close()
            for book in (reveals, groups, misses):
                if book is not None:
                    book.close()

    app = FastAPI(lifespan=lifespan)
    app.include_router(build_router(board, gateway_auth=gateway_auth, validator_hotkey=args.validator_hotkey,
                                    admit=admit, on_verdicts=on_verdicts, on_delivery=ledger.deliver,
                                    config=config,
                                    view=view, checkpoints=checkpoints, reveals=reveals,
                                    routing_stats=on_routing_stats,
                                    verify=not args.no_verify))
    app.state.board, app.state.ledger, app.state.pay, app.state.reveals = board, ledger, pay, reveals
    app.state.groups, app.state.misses, app.state.strike_pending = groups, misses, strike_pending
    app.state.spend_summary, app.state.stop_checkpoints = spend_summary, stop_checkpoints
    return app


def serve(args) -> None:
    import uvicorn

    if args.admit_all:
        checkpoints = None
        if args.lab_checkpoints_bucket:             # a scratch bucket (R2_* env, e.g. a local MinIO)
            from reliquary.rl_orders.pod_delivery import private_client
            from reliquary.tinker_market.checkpoints import OrderCheckpoints

            checkpoints = OrderCheckpoints(private_client(), args.lab_checkpoints_bucket, args.task_id)
        app = build_market(args, gateway_auth=lab_gateway_auth(), checkpoints=checkpoints)
    else:
        from reliquary.infrastructure import task_registry_store
        from reliquary.infrastructure.corpus_period_store import R2PeriodArchives
        from reliquary.infrastructure.corpus_record_store import BucketRecordStore
        from reliquary.tinker_market.ledger import TinkerLedger
        from reliquary.tinker_market.task import tinker_task
        from reliquary.validator.corpus_registration import RegisteredHotkeys, load_registered_hotkeys
        from reliquary.validator.corpus_settlement import R2Archives

        async def read_registry():
            return await task_registry_store.read_registry(strict=False)

        # The validator's hotkey: the signer's (the host's controllers sign remotely and hold no wallet), else the
        # wallet's.
        args.validator_hotkey = args.validator_hotkey or os.environ.get("RELIQUARY_SIGNER_EXPECTED_HOTKEY", "").strip()
        if not args.validator_hotkey:
            import bittensor as bt

            wallet = (bt.Wallet(name=args.wallet_name, hotkey=args.hotkey, path=args.wallet_path)
                      if args.wallet_path else bt.Wallet(name=args.wallet_name, hotkey=args.hotkey))
            args.validator_hotkey = wallet.hotkey.ss58_address
        entries, _ = asyncio.run(read_registry())
        if args.task_id not in entries:
            raise SystemExit(f"task {args.task_id!r} is not in the registry")
        task = tinker_task(entries[args.task_id])
        Path(args.state_dir).mkdir(parents=True, exist_ok=True)
        ledger = TinkerLedger(Path(args.state_dir) / "tinker-market.sqlite3")
        secret = managed_loop_secret(task, os.environ)
        pay = Pay(task, records=BucketRecordStore(), oldest_pending=ledger.oldest_unwritten,
                  loop_secret=secret,
                  archives=R2PeriodArchives(guard=R2Archives(served=lambda: (task.task_id,), served_only=True)))
        from reliquary.validator.rl_async_service import executor_trainer_auth

        from reliquary.infrastructure.storage import public_checkpoint_bucket, public_checkpoint_client
        from reliquary.validator.rl_observations import bucket_io

        put, get = bucket_io(public_checkpoint_client(), public_checkpoint_bucket())
        asyncio.run(check_loop_runner(task, secret, get))
        from reliquary.rl_orders import pod_delivery
        from reliquary.tinker_market.checkpoints import OrderCheckpoints

        checkpoints = OrderCheckpoints(pod_delivery.private_client(), os.getenv("R2_BUCKET_ID", "reliquary"),
                                       task.task_id,
                                       managed=bool((task.params.get("training_order") or {}).get("lora")))
        app = build_market(args, gateway_auth=executor_trainer_auth(task.task_id), pay=pay, ledger=ledger,
                           read_registry=read_registry, spend_put=put, checkpoints=checkpoints,
                           registered=RegisteredHotkeys(load=lambda: load_registered_hotkeys(args.netuid)))
    import bittensor  # noqa: F401 - loaded before unmuting: its import mutes every other logger

    unmute_logs()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


def mine(args) -> None:
    import bittensor as bt

    from reliquary.miner.vllm_generation import VLLMRolloutGenerator
    from reliquary.tinker_market.miner import AdapterCache, TinkerMiner

    wallet = bt.Wallet(name=args.wallet_name, hotkey=args.wallet_hotkey)
    generator = VLLMRolloutGenerator(args.model, max_model_len=args.max_model_len, max_num_seqs=args.max_num_seqs,
                                     gpu_memory_utilization=args.gpu_memory_utilization, max_loras=args.max_loras,
                                     max_lora_rank=args.max_lora_rank)
    miner = TinkerMiner(market_url=args.market_url, hotkey=wallet.hotkey.ss58_address,
                        sign=lambda binding: wallet.hotkey.sign(binding).hex(),
                        validator_hotkey=args.validator_hotkey, generator=generator,
                        cache=AdapterCache(Path(args.adapter_dir), max_adapters=args.max_adapters_on_disk),
                        eos_ids=[int(x) for x in args.eos_ids.split(",")], max_jobs=args.max_jobs)
    logging.info("tinker miner %s on %s", wallet.hotkey.ss58_address, args.market_url)
    import threading

    miner.run(threading.Event())                                # until killed: leasing, adapters, engine at once


def gateway(args) -> None:
    from reliquary.tinker_market.gateway_pod import run

    raise SystemExit(run())


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(prog="python -m reliquary.tinker_market")
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8790)
    s.add_argument("--vocab-size", type=int, default=1 << 20, help="bound on token ids (the gateway checks the rest)")
    s.add_argument("--lease-s", type=float, default=60.0)
    s.add_argument("--validator-hotkey", default="",
                   help="default: RELIQUARY_SIGNER_EXPECTED_HOTKEY, else the wallet's hotkey")
    s.add_argument("--network", default="finney")
    s.add_argument("--wallet-name", default="default")
    s.add_argument("--hotkey", default="default")
    s.add_argument("--wallet-path", default="")
    s.add_argument("--task-id", required=True)
    s.add_argument("--state-dir", default="tinker-market-state")
    s.add_argument("--netuid", type=int, default=81)
    s.add_argument("--verdicts", default="", help="also append the verdicts to this JSON-lines file")
    s.add_argument("--admit-all", action="store_true", help="lab only: no registration check, nothing published")
    s.add_argument("--no-verify", action="store_true", help="lab only: skip miner signatures")
    s.add_argument("--lab-model", default="", help="lab only (--admit-all): the base model the market announces")
    s.add_argument("--lab-revision", default="main", help="lab only: its revision")
    s.add_argument("--lab-checkpoints-bucket", default="",
                   help="lab only: mirror checkpoints to this bucket (R2_* env names the endpoint)")
    s.add_argument("--lab-stop-file", default="", help="lab only: the order counts as stopped once this file exists")
    m = sub.add_parser("mine")
    m.add_argument("--market-url", required=True, help="<validator front>/rl/<task> (the lab: <market>/rl)")
    m.add_argument("--validator-hotkey", required=True)
    m.add_argument("--wallet-name", default="default")
    m.add_argument("--wallet-hotkey", default="default")
    m.add_argument("--model", required=True)
    m.add_argument("--eos-ids", required=True, help="comma-separated stop ids when a job names none")
    m.add_argument("--adapter-dir", default="tinker-adapters")
    m.add_argument("--max-adapters-on-disk", type=int, default=64)
    m.add_argument("--max-loras", type=int, default=8)
    m.add_argument("--max-lora-rank", type=int, default=32)
    m.add_argument("--max-jobs", type=int, default=32)
    m.add_argument("--max-model-len", type=int, default=16384)
    m.add_argument("--max-num-seqs", type=int, default=256)
    m.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    sub.add_parser("gateway", help="a Tinker order's gateway pod (gateway_pod.py: its variables)")
    args = parser.parse_args(argv)
    {"serve": serve, "mine": mine, "gateway": gateway}[args.command](args)


if __name__ == "__main__":
    main()
