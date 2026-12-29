"""``python -m reliquary.base_market serve``: one base's market, every Tinker, eval and batch order of the base on it.

Base parameters (no base entry in the registry yet): ``RELIQUARY_BASE_MARKET_CEILING_USD`` (else the lowest USD
ceiling of its orders), ``RELIQUARY_BASE_MARKET_PAY`` (``shadow`` default, or ``on`` when the orders give a ceiling
and rates), ``RELIQUARY_BASE_MARKET_COMPAT_UNTIL`` (epoch: from then on miners with a USD offer come first);
``usd_per_alpha`` and the miners' alpha per period come from the orders (``base_params``);
``RELIQUARY_BASE_MARKET_BATCH_LIMIT``: a miner holds what it delivers in the time a job should take, and whoever holds
the least is served first (``batch.py``, ``share.py``): ``enforce`` (default), ``observe`` (measured and logged, nothing
changed) or ``off``;
``RELIQUARY_BASE_MARKET_FRONTS``: the processes that hold its port before it (``front.py``; default 3, 0: none);
``RELIQUARY_BASE_MARKET_MAX_CONTEXT``: the base's context in tokens (else the family's largest RL fit).

Agentic (signed-sandbox) orders of the base are played here by the orchestrator (``episodes.EpisodeSource``): its
sessions are opened under the validator's sandbox key (``RELIQUARY_SANDBOX_VALIDATOR_KEY_FILE`` /
``_KEY_ID``, the corpus validator's settings) with its own caps (``RELIQUARY_ORCHESTRATOR_MAX_LIVE``,
``RELIQUARY_ORCHESTRATOR_MAX_PER_ORDER``); without the key such an order waits unattached. Its episodes are graded
here too (``SignedEpisodeGrader``, from each signed final): the order control does not serve a market order."""
from __future__ import annotations

import argparse
import asyncio
import faulthandler
import gc
import logging
import math
import os
import time
from collections.abc import Mapping
from pathlib import Path

from reliquary.agentic.runner import runner_factory_for  # noqa: F401 - re-exported (shared with the loop)
from reliquary.sandbox.orchestrator import (  # noqa: F401 - re-exported (shared with the loop)
    ORCHESTRATOR_SESSION_PREFIX, orchestrator_sessions, orchestrator_sessions_on, orchestrator_status,
)

from reliquary.base_market.front import CORE_KEEPALIVE_S

logger = logging.getLogger("reliquary.base_market")

CEILING_ENV, PAY_ENV, COMPAT_ENV = ("RELIQUARY_BASE_MARKET_CEILING_USD", "RELIQUARY_BASE_MARKET_PAY",
                                    "RELIQUARY_BASE_MARKET_COMPAT_UNTIL")
TRUST_ENV = "RELIQUARY_BASE_MARKET_TRUST_START"     # units in flight a new (hotkey, base) starts with
LIMIT_ENV = "RELIQUARY_BASE_MARKET_BATCH_LIMIT"     # enforce (default), observe (logged, nothing changed) or off
CONTEXT_ENV = "RELIQUARY_BASE_MARKET_MAX_CONTEXT"
# Python's own event loop: uvloop up to 0.23 may close twice a connection given up, or reset by the other side, while
# it opens (MagicStack/uvloop#738, #785). By the second time, its number may belong to another connection.
LOOP = "asyncio"
STORE_CONNECTIONS = 128     # to the bucket, for every order together (an order's flush writes 16 records at once)


def base_tasks(entries: Mapping, model_id: str, revision: str) -> dict:
    """The tasks of ``model_id@revision`` that run (active, or retired until their bill is final): its Tinker
    orders, and the eval and batch orders intake gave its market (``params.base_market``)."""
    from reliquary.base_market.orders import is_market_order_entry, order_task
    from reliquary.tinker_market.task import is_tinker_entry, tinker_task
    from reliquary.validator.rl_supervisor import task_model

    out = {}
    for task_id, entry in entries.items():
        if entry.status not in ("active", "retired"):
            continue
        try:
            if is_tinker_entry(entry):
                if (str(entry.contract["model_id"]) == model_id
                        and str(entry.contract["model_revision"]) == revision):
                    out[task_id] = tinker_task(entry)
            elif is_market_order_entry(entry) and task_model(entry) == {"id": model_id, "revision": revision}:
                out[task_id] = order_task(entry, model_id, revision)
        except ValueError as exc:
            logger.warning("base market: %s skipped (%s)", task_id, exc)
    return out


def base_params(tasks: Mapping, env: Mapping[str, str]) -> dict:
    """The base's ceiling (USD per M units) and rates from its orders: a Tinker order's ``training_order``, a market
    order's own price params (``corpus_periods.usd_price_params``); the env's ceiling first. ``on`` pay needs a
    ceiling, a USD per alpha and the miners' alpha per period: a base without them stays ``shadow``."""
    from reliquary.validator import corpus_periods as cp

    usd, rate = [], []
    for t in tasks.values():
        order = t.params.get("training_order") or {}
        if order.get("max_price_usd_per_mtoken"):
            usd.append(float(order["max_price_usd_per_mtoken"]))
        if order.get("usd_per_alpha"):
            rate.append(float(order["usd_per_alpha"]))
        if t.params.get("base_market") is True:
            if t.params.get(cp.MAX_PRICE_USD_OUTPUT_PARAM):
                usd.append(float(t.params[cp.MAX_PRICE_USD_OUTPUT_PARAM]))
            if t.params.get(cp.MAX_PRICE_ALPHA_USD_PARAM):
                rate.append(float(t.params[cp.MAX_PRICE_ALPHA_USD_PARAM]))
    emission = [float(t.emission) for t in tasks.values() if t.emission]
    ceiling = float(env[CEILING_ENV]) if env.get(CEILING_ENV) else (min(usd) if usd else 0.0)
    pay_mode = str(env.get(PAY_ENV) or "shadow").strip().lower()
    derived = bool(ceiling > 0 and rate and emission)
    if pay_mode == "on" and not derived:
        logger.error("base market: pay on asked but no ceiling (%s), USD per alpha (%s) or miner alpha per period "
                     "(%s) derivable from the orders; stays shadow", ceiling, rate[-1:] or None,
                     emission[-1:] or None)
        pay_mode = "shadow"
    return {"ceiling_usd": ceiling,
            "usd_per_alpha": rate[-1] if rate else 1.0,
            "miner_alpha_per_period": emission[-1] if emission else 1.0,
            "pay_mode": pay_mode, "derived": derived,
            "compat_until": float(env[COMPAT_ENV]) if env.get(COMPAT_ENV) else math.inf,
            "trust_start": float(env[TRUST_ENV]) if env.get(TRUST_ENV) else 1_500_000.0,
            "batch_limit": env.get(LIMIT_ENV, "").strip().lower() or "enforce"}


def refresh_params(market, tasks: Mapping, env: Mapping[str, str]) -> None:
    """At each registry read: the base's rates and ceiling from its orders (kept as last derived while they give
    none), and ``on`` pay applied once derivable when the env asks for it. Never back to shadow (a restart is)."""
    p = base_params(tasks, env)
    market.compat_until = p["compat_until"]
    if p["ceiling_usd"] > 0:
        market.admission.ceiling_usd = p["ceiling_usd"]
    if p["derived"]:
        market.usd_per_alpha, market.miner_alpha_per_period = p["usd_per_alpha"], p["miner_alpha_per_period"]
    if p["pay_mode"] == "on":
        market.switch_pay_on()


def base_context(family, env: Mapping[str, str]) -> int | None:
    """The base's context in tokens: the env's, else the family's largest RL fit, else None (not checked)."""
    if env.get(CONTEXT_ENV):
        return int(env[CONTEXT_ENV])
    fits = [int(f.max_context) for f in (family.rl_fit if family is not None else ())]
    return max(fits) if fits else None


def episode_runner_factory(spec, renderer):
    """``runner_factory(grant, keep_renderer)`` of an agentic order: the shared ``EpisodeRunner`` on the grant's
    gateway, each episode's renderer the job's (a native job's built from its record 0)."""
    return runner_factory_for(renderer, int(spec.episode.max_turns))


async def episode_order_source(spec, task, *, market, records, ledgers, adapter, mint, checkpoint_dir):
    """An agentic order's source: its job's renderer and prompts, its sessions' view of its rows, and its grader
    (``SignedEpisodeGrader``: each episode's grade document from its signed final, what the admin's grading and the
    export read)."""
    from reliquary.base_market.episodes import EpisodeSource, episode_job_view
    from reliquary.agentic.renderers import base_job_turn_renderer
    from reliquary.environment.agentic_swe import job_signed_source
    from reliquary.validator.sandbox_wiring import signed_job_view
    from reliquary.validator.signed_grading import SignedEpisodeGrader

    sessions = market.sessions
    if sessions is None:
        why = (getattr(market, "orchestrator", None) or {}).get("reason", "the sandbox key is not set")
        raise ValueError(f"job {spec.job_id} is agentic: the orchestrator is disabled on this host ({why})")
    view, config = episode_job_view(spec, audit_q=float(task.audit_params.get("audit_q", 1.0)))
    directory = await checkpoint_dir(spec)
    # The base's family plays the job's harness, or the order is refused here (ValueError: not attached).
    renderer = await asyncio.to_thread(base_job_turn_renderer, spec, directory, model=market.model_id)
    prompts = await asyncio.to_thread(job_signed_source, spec, use_served=False)
    sessions.views[spec.job_id] = await asyncio.to_thread(signed_job_view, spec)
    return EpisodeSource(view, market=market, open_session=sessions,
                         runner_factory=episode_runner_factory(spec, renderer), records=records,
                         clock=market.clock, max_live=sessions.max_live, config=config, adapter=adapter,
                         mint_url=mint, prompt_of=prompts.prompt, ledgers=ledgers, order_id=task.task_id,
                         grader=SignedEpisodeGrader(job=spec, records=records, source=prompts))


async def job_checkpoint_dir(spec) -> str:
    """The job's pinned checkpoint, tokenizer and config files only (its renderer's)."""
    from reliquary.validator.eval_control import _model_files

    return await asyncio.to_thread(_model_files, spec.checkpoint_repo, spec.checkpoint_revision)


def parse_factors(text: str):
    """``edges:f:g``, e.g. ``8192,32768,65536:1,2.05,3.06,5.45:0.076`` (a lab's table for a base without one)."""
    from reliquary.models.spec import MarketFactors

    edges, f, g = text.split(":")
    return MarketFactors(tuple(int(x) for x in edges.split(",")), tuple(float(x) for x in f.split(",")), float(g))


def lab_task(args):
    """The lab's one order (``--lab-task``): open, no deadline, no token limit."""
    from reliquary.tinker_market.task import TinkerTask

    return TinkerTask(task_id=args.lab_task, job_id=args.lab_task, model_id=args.model_id,
                      model_revision=args.revision, cap=0.0, max_price=None, audit_params={}, active=True,
                      admitting=True)


def serve_lab(args) -> None:
    """Nothing on the subnet: one order, every hotkey admitted, its gateway's bearer from
    ``RELIQUARY_TINKER_MARKET_TOKEN``, checkpoints in ``--lab-checkpoints-bucket``, verdicts appended to
    ``--verdicts``; deliveries and verdict documents stay in the market's ledger (nothing is paid)."""
    import hmac
    import json
    import time

    import uvicorn

    from reliquary.base_market.runtime import BaseMarket, OrderRuntime, build_base_app
    from reliquary.models.registry import family_for_repo

    token = os.environ["RELIQUARY_TINKER_MARKET_TOKEN"]

    async def auth(given: str) -> bool:
        return bool(token) and hmac.compare_digest(given, token)

    task = lab_task(args)

    async def read_tasks():
        return {task.task_id: task}

    def make_order(t) -> OrderRuntime:
        checkpoints = None
        if args.lab_checkpoints_bucket:
            from reliquary.rl_orders.pod_delivery import private_client
            from reliquary.tinker_market.checkpoints import OrderCheckpoints

            checkpoints = OrderCheckpoints(private_client(), args.lab_checkpoints_bucket, t.task_id)
        return OrderRuntime(task=t, auth=auth, checkpoints=checkpoints)

    family = family_for_repo(args.model_id)
    factors = (parse_factors(args.lab_factors) if args.lab_factors
               else family.market_factors if family is not None else None)
    market = BaseMarket(args.model_id, args.revision, state_dir=Path(args.state_dir), read_tasks=read_tasks,
                        make_order=make_order, factors=factors, vocab_size=args.vocab_size,
                        ceiling_usd=args.lab_ceiling_usd, usd_per_alpha=1.0, miner_alpha_per_period=1.0,
                        pay_mode=args.lab_pay, lease_s=args.lease_s, max_context=base_context(family, os.environ))
    if args.verdicts:
        intake = market.on_verdicts

        async def logged(rows):
            with open(args.verdicts, "a") as handle:
                for row in rows:
                    handle.write(json.dumps(row | {"received": time.time()}) + "\n")
            return await intake(rows)

        market.on_verdicts = logged
    asyncio.run(market.refresh())
    app = build_base_app(market, validator_hotkey=args.validator_hotkey or "5Lab", verify=not args.no_verify)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info", loop=LOOP,
                timeout_graceful_shutdown=SHUTDOWN_REQUESTS_S)


def market_settler_kw(task, market) -> dict | None:
    """How a priced order's periods are settled on a market that pays; None in shadow (as a market of its own). Which
    periods the collector pays is read from the registry (``payout_rail_from``), as the weights and the payer read it:
    one of those periods marked with another rail is paid by neither."""
    from reliquary.shared.task_registry import payout_rail_from

    if not market.pricing.applied:
        return None
    return {"pay_as_bid": True, "collector_from": payout_rail_from(task.params), "residual": dict}


def r2_archives(task):
    """An order's settled-period archives in R2, scoped to the order."""
    from reliquary.infrastructure.corpus_period_store import R2PeriodArchives
    from reliquary.validator.corpus_settlement import R2Archives

    return R2PeriodArchives(guard=R2Archives(served=lambda: (task.task_id,), served_only=True))


def make_market_order(task, *, market, jobs, decoder, registry=None, archives=r2_archives, records=None,
                      eval_store=None, checkpoint_dir=job_checkpoint_dir, retire=None):
    """An eval or batch order: no gateway, its prompts put on the board by its source. ``jobs``: the job store
    (manifest and slot ledger); ``decoder(eos)`` (async): the completion text function; ``registry``: the adapter
    registry (default: the private bucket's); ``archives(task)``: its settled-period archives; ``records`` and
    ``eval_store`` default to the bucket's. The base task (``base_task.is_base_task``) is served as background work,
    paid by the fixed share, and retired once drained (``retire(task_id, job_id)``, default ``base_task.retire``)."""
    from reliquary.base_market import base_task
    from reliquary.base_market.orders import ADAPTER_URL_TTL_S, OrderSource, load_job_view
    from reliquary.base_market.runtime import OrderRuntime
    from reliquary.tinker_market.__main__ import Pay
    from reliquary.tinker_market.jobs import Adapter

    if records is None:
        from reliquary.infrastructure.corpus_record_store import BucketRecordStore

        records = BucketRecordStore()
    background = base_task.is_base_task(task)

    def oldest_pending():
        return market.ledger.oldest_unwritten(order_id=task.task_id)

    if background:
        pay = base_task.base_task_pay(task, records=records, clock=market.clock, oldest_pending=oldest_pending,
                                      archives=archives(task))
    else:
        pay = Pay(task, records=records, clock=market.clock, oldest_pending=oldest_pending, archives=archives(task),
                  settler_kw=market_settler_kw(task, market))

    async def no_gateway(token: str) -> bool:
        return False

    async def source():
        nonlocal registry
        spec, _ = await jobs.read_job(task.job_id)
        if spec is None:
            raise ValueError(f"job {task.job_id} has no manifest")
        adapter = mint = None
        named = (spec.market or {}).get("adapter")
        if named is not None:
            if registry is None:
                from reliquary.adapters.registry import AdapterRegistry, R2Blobs

                registry = AdapterRegistry(R2Blobs())
            adapter = Adapter(named["sha256"], "", int(named["rank"]))

            def mint(sha: str) -> str:
                return registry.signed_url(sha, ADAPTER_URL_TTL_S)
        if spec.episode is not None:
            return await episode_order_source(spec, task, market=market, records=records, ledgers=jobs,
                                              adapter=adapter, mint=mint, checkpoint_dir=checkpoint_dir)
        store = eval_store
        if store is None:
            from reliquary.eval.storage import SubnetEvalStore

            store = SubnetEvalStore()
        view = await load_job_view(spec, store, audit_q=float(task.audit_params.get("audit_q", 1.0)),
                                   job_class=base_task.BACKGROUND if background else "elastic")
        return OrderSource(view, records=records, adapter=adapter, factors=market.factors, clock=market.clock,
                           ledgers=jobs, mint_url=mint, decode=await decoder(spec.eos_token_id),
                           order_id=task.task_id, max_rows=getattr(market, "reveal_max_rows", None))

    async def finish():
        await (retire or base_task.retire)(task.task_id, task.job_id)

    return OrderRuntime(task=task, auth=no_gateway, pay=pay, kind="order", source_factory=source,
                        background=background, finish=finish if background else None)


def serve(args) -> None:
    if args.lab_task:
        serve_lab(args)
        return
    import json

    import uvicorn

    from reliquary.base_market.runtime import BaseMarket, OrderRuntime, build_base_app
    from reliquary.base_market.trust import TrustRamp
    from reliquary.corpus.encoding import completion_text
    from reliquary.infrastructure import task_registry_store
    from reliquary.infrastructure.corpus_job_store import BucketJobStore
    from reliquary.infrastructure.corpus_record_store import BucketRecordStore
    from reliquary.infrastructure.storage import public_checkpoint_bucket, public_checkpoint_client
    from reliquary.models.registry import family_for_repo
    from reliquary.rl_orders import pod_delivery
    from reliquary.tinker_market.__main__ import Pay, managed_loop_secret, unmute_logs
    from reliquary.tinker_market.checkpoints import OrderCheckpoints
    from reliquary.tinker_market.spend import TinkerSpendPublisher, tinker_spend_summary
    from reliquary.validator import corpus_periods as cp
    from reliquary.validator.corpus_period_settlement import ADMISSION_SLACK_SECONDS
    from reliquary.validator.corpus_registration import RegisteredHotkeys, load_registered_hotkeys
    from reliquary.validator.rl_async_service import executor_trainer_auth
    from reliquary.validator.rl_observations import bucket_io
    from reliquary.validator.rl_spend import spend_key

    args.validator_hotkey = args.validator_hotkey or os.environ.get("RELIQUARY_SIGNER_EXPECTED_HOTKEY", "").strip()
    if not args.validator_hotkey:
        import bittensor as bt

        wallet = (bt.Wallet(name=args.wallet_name, hotkey=args.hotkey, path=args.wallet_path)
                  if args.wallet_path else bt.Wallet(name=args.wallet_name, hotkey=args.hotkey))
        args.validator_hotkey = wallet.hotkey.ss58_address
    put, get = bucket_io(public_checkpoint_client(), public_checkpoint_bucket())
    holder: dict = {}

    async def read_tasks():
        entries, _ = await task_registry_store.read_registry(strict=False)
        tasks = base_tasks(entries, args.model_id, args.revision)
        market = holder.get("market")
        if market is not None:
            refresh_params(market, tasks, os.environ)
        return tasks

    jobs = BucketJobStore()
    records = BucketRecordStore(max_pool_connections=STORE_CONNECTIONS)     # one storage client for every order

    async def decoder(eos: int):
        """The base's completion text (the corpus path's spelling: the trailing terminator dropped)."""
        tokenizer = holder.get("tokenizer")
        if tokenizer is None:
            from reliquary.validator.eval_control import load_cpu_tokenizer

            tokenizer, _ = await asyncio.to_thread(load_cpu_tokenizer, args.model_id, args.revision)
            holder["tokenizer"] = tokenizer
        return lambda tokens: completion_text(tokenizer, tokens, eos)

    def make_order(task) -> OrderRuntime:
        if task.params.get("base_market") is True:
            return make_market_order(task, market=holder["market"], jobs=jobs, decoder=decoder, records=records)
        market = holder["market"]
        pay = Pay(task, records=records,
                  oldest_pending=lambda: market.ledger.oldest_unwritten(order_id=task.task_id),
                  loop_secret=managed_loop_secret(task, os.environ),
                  archives=r2_archives(task),
                  settler_kw=market_settler_kw(task, market))
        checkpoints = OrderCheckpoints(pod_delivery.private_client(), os.getenv("R2_BUCKET_ID", "reliquary"),
                                       task.task_id, managed=bool((task.params.get("training_order") or {}).get("lora")))
        runtime = OrderRuntime(task=task, auth=executor_trainer_auth(task.task_id), pay=pay, checkpoints=checkpoints)

        async def summary(now: float) -> dict:
            state, _ = await pay.records.read_settlement(pay.job_id)
            open_jobs = sum(1 for j in market.board._jobs.values() if j.order_id == task.task_id)
            final = await asyncio.to_thread(checkpoints.final_state, now)
            oldest = market.ledger.oldest_unwritten(order_id=task.task_id)
            through = cp.closed_through(now=now, oldest_pending=oldest, genesis=cp.PERIOD_EPOCH,
                                        slack=ADMISSION_SLACK_SECONDS)
            return tinker_spend_summary(
                task_id=task.task_id, max_price=float(pay.task.max_price or 0.0),
                emission=float(pay.task.emission or 0.0), state=state or {}, open_periods=pay.settler.open_periods,
                stopped_at=runtime.stopped_at, settled_through=through, settle_margin_s=ADMISSION_SLACK_SECONDS,
                pending={"open_jobs": open_jobs, "unwritten": market.ledger.unwritten(task.task_id)}, now=now,
                final_saves=final)

        async def past_stop() -> float | None:
            last = json.loads(await get(spend_key(task.task_id)) or "{}")
            return last.get("stopped_at") if last.get("stopped") else None

        runtime.spend, runtime.past_stop = TinkerSpendPublisher(summary, put, task_id=task.task_id), past_stop
        return runtime

    entries, _ = asyncio.run(task_registry_store.read_registry(strict=False))
    p = base_params(base_tasks(entries, args.model_id, args.revision), os.environ)
    family = family_for_repo(args.model_id)
    registered = RegisteredHotkeys(load=lambda: load_registered_hotkeys(args.netuid))
    market = BaseMarket(args.model_id, args.revision, state_dir=Path(args.state_dir), read_tasks=read_tasks,
                        make_order=make_order, factors=family.market_factors if family is not None else None,
                        vocab_size=args.vocab_size, ceiling_usd=p["ceiling_usd"], usd_per_alpha=p["usd_per_alpha"],
                        miner_alpha_per_period=p["miner_alpha_per_period"], pay_mode=p["pay_mode"],
                        compat_until=p["compat_until"], lease_s=args.lease_s,
                        trust=TrustRamp(start_units=p["trust_start"]),
                        batch_limit=p["batch_limit"],
                        registered=registered, coldkey_of=registered.coldkey,
                        max_context=base_context(family, os.environ))
    holder["market"] = market
    market.sessions, market.orchestrator = orchestrator_status(os.environ, hotkey=args.validator_hotkey)
    market_audit(market)
    import bittensor  # noqa: F401 - loaded before unmuting: its import mutes every other logger

    unmute_logs()                       # before the refresh: what a restart finds wrong is logged there
    asyncio.run(market.refresh())
    # The orders just loaded stay for long: the collector's later passes, which stop the loop, no longer go through
    # them. An order let go is still freed, by its reference count.
    gc.collect()
    gc.freeze()
    fronts = market_fronts(market, args, os.environ)
    app = build_base_app(market, validator_hotkey=args.validator_hotkey, verify=not args.no_verify, fronts=fronts)
    where = {"host": args.host, "port": args.port} if fronts is None else {"uds": fronts.core}
    uvicorn.run(app, **where, log_level="info", loop=LOOP, timeout_keep_alive=CORE_KEEPALIVE_S,
                timeout_graceful_shutdown=SHUTDOWN_REQUESTS_S)


def market_fronts(market, args, env: Mapping):
    """The processes that hold the market's port before it (``front``), None when set to 0."""
    from reliquary.base_market.front import FrontPool, fronts_from_env

    count = fronts_from_env(env)
    if not count:
        return None
    book = market.reveals
    return FrontPool(count, host=args.host, port=args.port, validator_hotkey=args.validator_hotkey,
                     verify=not args.no_verify,
                     book=None if book is None else (str(book.path.resolve()), book.base, book.deadline_s))


# How long a stop waits for the requests in flight. Without a bound the miners' open calls held it until it was killed,
# before the running episodes were ended: their boxes kept their gateway's places for hours (2026-12-29).
SHUTDOWN_REQUESTS_S = 5
DRAND_ROUNDS_KEPT = 4096             # over three hours of rounds


def drand_randomness():
    """The drand round after a sequence's receipt (the miner cannot know it); LookupError until it is out."""
    from reliquary.validator.corpus_auditor import BEACON_GRACE_SECONDS
    from reliquary.validator.corpus_validator import LazyRoundAt, drand_beacon

    round_at = LazyRoundAt()
    seen: dict[int, str] = {}       # a burst's thousands of sequences share a few rounds: no thread hop for each

    async def randomness(received_at: float) -> str | None:
        number = int(round_at(received_at)) + 1
        if int(round_at(time.time() - BEACON_GRACE_SECONDS)) <= number:
            raise LookupError("drand round not out yet")
        if number not in seen:
            value = await asyncio.to_thread(drand_beacon, number)
            if value is None:
                return None                             # not kept: asked again for the next sequence
            while len(seen) >= DRAND_ROUNDS_KEPT:
                seen.pop(next(iter(seen)))
            seen[number] = value
        return seen[number]

    return randomness


def market_audit(market, *, registry=None, randomness=None):
    """The audit of the market's eval and batch orders: each order's records, parameters and judge, the drand
    round after a sequence's receipt (``randomness``), adapter URLs and the load tests of its family's validating
    adapters from the adapter ``registry`` (default: the private bucket's)."""
    from reliquary.base_market.audit import ADAPTER_URL_TTL_S, for_market, market_audit_params, validating_lister

    def runtime(order: str):
        return market.orders.get(order) or market.detached[order]

    if registry is None:
        from reliquary.adapters.registry import AdapterRegistry, R2Blobs

        registry = AdapterRegistry(R2Blobs())
    return for_market(
        market, records_of=lambda order: runtime(order).pay.records,
        params_of=lambda order: market_audit_params(runtime(order).task.audit_params,
                                                    runtime(order).source.job.kind),
        judge_of=lambda order: runtime(order).source.job.judge,
        randomness=randomness if randomness is not None else drand_randomness(),
        adapter_url=lambda sha: registry.signed_url(sha, ADAPTER_URL_TTL_S),
        load_tests=(validating_lister(registry, market.family.id, clock=market.clock)
                    if market.family is not None else None))


def main(argv=None) -> None:
    faulthandler.enable()     # a death in native code says in the log where each thread was
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(prog="python -m reliquary.base_market")
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--model-id", required=True)
    s.add_argument("--revision", required=True)
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8791)
    s.add_argument("--state-dir", default="base-market-state")
    s.add_argument("--vocab-size", type=int, default=1 << 20)
    s.add_argument("--lease-s", type=float, default=60.0)
    s.add_argument("--validator-hotkey", default="")
    s.add_argument("--network", default="finney")
    s.add_argument("--wallet-name", default="default")
    s.add_argument("--hotkey", default="default")
    s.add_argument("--wallet-path", default="")
    s.add_argument("--netuid", type=int, default=81)
    s.add_argument("--no-verify", action="store_true", help="lab only: skip miner signatures")
    s.add_argument("--lab-task", default="", help="lab: serve this one order, nothing on the subnet")
    s.add_argument("--lab-pay", default="shadow", choices=("shadow", "on"))
    s.add_argument("--lab-ceiling-usd", type=float, default=1.0)
    s.add_argument("--lab-factors", default="", help="lab: edges:f:g for a base without a factor table")
    s.add_argument("--lab-checkpoints-bucket", default="")
    s.add_argument("--verdicts", default="", help="lab: also append the verdicts to this JSON-lines file")
    args = parser.parse_args(argv)
    {"serve": serve}[args.command](args)


if __name__ == "__main__":
    main()
