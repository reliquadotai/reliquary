"""``python -m reliquary.tinker_market serve|mine``: a ``tinker:<base>`` market and its miners.

``serve`` runs the market of one task on the corpus pay path (``ledger.py``): miners admitted when registered on
``--netuid`` and not banned in the job's miners document, paid samples written as the job's verdicts, each closed
period settled by ``CorpusPeriodSettler`` into the task's period archive. ``--admit-all`` (the lab): every hotkey
admitted, nothing written or paid. ``mine`` runs one miner: a vLLM engine on the base model with multi-LoRA, the
wallet's hotkey signing its requests.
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
from pathlib import Path

UPKEEP_EVERY_S = 10.0
SETTLE_EVERY_S = 60.0

logger = logging.getLogger("reliquary.tinker_market")


class Pay:
    """The corpus pay path of one task: its job's record store, miners document and settler."""

    def __init__(self, *, task_id: str, job_id: str, cap: float, max_price: float | None, records, archives,
                 oldest_pending, audit_params=None, clock=time.time) -> None:
        from reliquary.corpus.audit_policy import AuditParams
        from reliquary.validator.corpus_miner_states import MinerStates
        from reliquary.validator.corpus_period_settlement import CorpusPeriodSettler
        from reliquary.validator.corpus_validator import ban_check

        self.job_id, self.records, self.clock = job_id, records, clock
        self.params = audit_params or AuditParams()
        self.miner_states = MinerStates(records, job_id, clock=clock)
        self.is_banned = ban_check(self.miner_states, self.params, clock=clock)
        self.settler = CorpusPeriodSettler(task_id=task_id, job_id=job_id, cap=cap, records=records,
                                           archives=archives, oldest_pending=oldest_pending, clock=clock,
                                           max_price=max_price)

    async def strike(self, hotkey: str) -> None:
        """One confirmed failure (``audit_policy``): suspect, banned after ``ban_after_failures``."""
        from reliquary.corpus.audit_policy import after_confirmed_failure

        now = self.clock()
        # the miners document keys a failure by a 64-hex submission id: one per strike
        failure = hashlib.sha256(f"tinker-strike:{self.job_id}:{hotkey}:{uuid.uuid4()}".encode()).hexdigest()
        await self.miner_states.update(hotkey, lambda m: after_confirmed_failure(
            m, self.params, now, failure, received_at=now))
        logger.warning("tinker market: strike on %s", hotkey)



def build_market(args, *, pay: Pay | None = None, registered=None, ledger=None):
    """The app and its upkeep (sweep, outbox flush, settlement), from parsed ``serve`` args. Without ``pay`` (the
    lab) nothing is written or paid."""
    from fastapi import FastAPI

    from reliquary.tinker_market.jobs import JobBoard
    from reliquary.tinker_market.ledger import TinkerLedger
    from reliquary.tinker_market.routes import build_router

    token = os.environ["RELIQUARY_TINKER_MARKET_TOKEN"]
    board = JobBoard(vocab_size=args.vocab_size, lease_s=args.lease_s)
    state = Path(args.state_dir)
    state.mkdir(parents=True, exist_ok=True)
    ledger = ledger or TinkerLedger(state / "tinker-market.sqlite3")
    log = Path(args.verdicts) if args.verdicts else None

    async def admit(hotkey: str):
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
        counts, struck = ledger.intake(rows, forfeited=banned.__contains__)
        if pay is not None:
            for hotkey in struck:
                await pay.strike(hotkey)
        return counts

    async def upkeep() -> None:
        while True:
            await asyncio.sleep(UPKEEP_EVERY_S)
            try:
                board.sweep()
                ledger.prune()
                if pay is not None:
                    await ledger.flush(pay.records, pay.job_id, pay.settler.observe)
            except Exception:  # noqa: BLE001 - the next pass retries; a stopped loop would stop pay
                logger.exception("tinker market upkeep failed")

    @contextlib.asynccontextmanager
    async def lifespan(_app):
        tasks = [asyncio.create_task(upkeep())]
        if pay is not None:
            from reliquary.validator.corpus_validator import settle_forever

            tasks.append(asyncio.create_task(settle_forever(args.task_id, pay.settler, SETTLE_EVERY_S)))
        if registered is not None:
            await registered.refresh()
            tasks.append(asyncio.create_task(registered.refresh_forever()))
        try:
            yield
        finally:
            for task in tasks:
                task.cancel()
            ledger.close()

    app = FastAPI(lifespan=lifespan)
    app.include_router(build_router(board, gateway_token=token, validator_hotkey=args.validator_hotkey,
                                    admit=admit, on_verdicts=on_verdicts, on_delivery=ledger.deliver,
                                    verify=not args.no_verify))
    app.state.board, app.state.ledger, app.state.pay = board, ledger, pay
    return app


def serve(args) -> None:
    import uvicorn

    pay = registered = None
    if not args.admit_all:
        from reliquary.infrastructure.corpus_period_store import R2PeriodArchives
        from reliquary.infrastructure.corpus_record_store import BucketRecordStore
        from reliquary.tinker_market.ledger import TinkerLedger
        from reliquary.validator.corpus_registration import RegisteredHotkeys, load_registered_hotkeys
        from reliquary.validator.corpus_settlement import R2Archives

        Path(args.state_dir).mkdir(parents=True, exist_ok=True)
        ledger = TinkerLedger(Path(args.state_dir) / "tinker-market.sqlite3")
        registered = RegisteredHotkeys(load=lambda: load_registered_hotkeys(args.netuid))
        pay = Pay(task_id=args.task_id, job_id=args.job_id or args.task_id, cap=args.cap, max_price=args.max_price or None,
                  records=BucketRecordStore(), oldest_pending=ledger.oldest_unwritten,
                  archives=R2PeriodArchives(guard=R2Archives(served=lambda: (args.task_id,), served_only=True)))
        app = build_market(args, pay=pay, registered=registered, ledger=ledger)
    else:
        app = build_market(args)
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
    while True:
        try:
            miner.run_once()
        except Exception:  # noqa: BLE001 - a failed round (network, bad job) must not stop the miner
            logging.exception("round failed")
            time.sleep(5)


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(prog="python -m reliquary.tinker_market")
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8790)
    s.add_argument("--vocab-size", type=int, required=True)
    s.add_argument("--lease-s", type=float, default=60.0)
    s.add_argument("--validator-hotkey", required=True)
    s.add_argument("--task-id", required=True)
    s.add_argument("--job-id", default="", help="the corpus job whose records hold the verdicts")
    s.add_argument("--state-dir", default="tinker-market-state")
    s.add_argument("--cap", type=float, default=0.0, help="the task's pool share per period")
    s.add_argument("--max-price", type=float, default=0.0, help="pool share per verified token")
    s.add_argument("--netuid", type=int, default=81)
    s.add_argument("--verdicts", default="", help="also append the verdicts to this JSON-lines file")
    s.add_argument("--admit-all", action="store_true", help="lab only: no registration check, nothing published")
    s.add_argument("--no-verify", action="store_true", help="lab only: skip miner signatures")
    m = sub.add_parser("mine")
    m.add_argument("--market-url", required=True)
    m.add_argument("--validator-hotkey", required=True)
    m.add_argument("--wallet-name", default="default")
    m.add_argument("--wallet-hotkey", default="default")
    m.add_argument("--model", required=True)
    m.add_argument("--eos-ids", required=True, help="comma-separated stop ids when a job names none")
    m.add_argument("--adapter-dir", default="tinker-adapters")
    m.add_argument("--max-adapters-on-disk", type=int, default=64)
    m.add_argument("--max-loras", type=int, default=16)
    m.add_argument("--max-lora-rank", type=int, default=32)
    m.add_argument("--max-jobs", type=int, default=32)
    m.add_argument("--max-model-len", type=int, default=16384)
    m.add_argument("--max-num-seqs", type=int, default=256)
    m.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    args = parser.parse_args(argv)
    serve(args) if args.command == "serve" else mine(args)


if __name__ == "__main__":
    main()
