"""``python -m reliquary.tinker_market serve|mine``: a ``tinker:<base>`` market and its miners.

``serve`` runs the market of one task: miners admitted when registered on ``--netuid`` and not banned by the
ledger, every sequence they deliver recorded, the gateway's verdicts credited and each closed period published as
the task's period archive (``ledger.py``). ``--admit-all`` (the lab): every hotkey admitted, nothing published.
``mine`` runs one miner: a vLLM engine on the base model with multi-LoRA, the wallet's hotkey signing its requests.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import os
import time
from pathlib import Path

SETTLE_EVERY_S = 60.0


def build_market(args, *, archives=None, registered=None):
    """The app and its upkeep coroutine (sweep, settle, publish), from parsed ``serve`` args."""
    from fastapi import FastAPI

    from reliquary.tinker_market.jobs import JobBoard
    from reliquary.tinker_market.ledger import LedgerConfig, TinkerLedger
    from reliquary.tinker_market.routes import build_router

    token = os.environ["RELIQUARY_TINKER_MARKET_TOKEN"]
    board = JobBoard(vocab_size=args.vocab_size, lease_s=args.lease_s)
    state = Path(args.state_dir)
    state.mkdir(parents=True, exist_ok=True)
    ledger = TinkerLedger(state / "tinker-market.sqlite3",
                          LedgerConfig(task_id=args.task_id, cap=args.cap, max_price=args.max_price))
    log = Path(args.verdicts) if args.verdicts else None

    async def admit(hotkey: str):
        if ledger.banned_until(hotkey) is not None:
            return "banned"
        if registered is None:
            return True
        why = await registered.reason(hotkey)
        return True if why is None else why

    def on_verdicts(rows: list[dict]) -> dict:
        if log is not None:
            with log.open("a") as handle:
                for row in rows:
                    handle.write(json.dumps(row | {"received": time.time()}) + "\n")
        return ledger.intake(rows)

    async def upkeep() -> None:
        while True:
            await asyncio.sleep(SETTLE_EVERY_S)
            try:
                board.sweep()
                settled = ledger.settle()
                if settled:
                    logging.info("tinker market: settled periods %s", [d["work_period"] for d in settled])
                if archives is not None:
                    await ledger.publish(archives)
            except Exception:  # noqa: BLE001 - the next pass retries; a stopped loop would stop pay
                logging.exception("tinker market upkeep failed")

    @contextlib.asynccontextmanager
    async def lifespan(_app):
        tasks = [asyncio.create_task(upkeep())]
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

    @app.get("/tinker/balances")
    async def balances():
        return ledger.balances()

    app.state.board, app.state.ledger = board, ledger
    return app


def serve(args) -> None:
    import uvicorn

    archives = registered = None
    if not args.admit_all:
        from reliquary.infrastructure.corpus_period_store import R2Archives, R2PeriodArchives
        from reliquary.validator.corpus_registration import RegisteredHotkeys, load_registered_hotkeys

        registered = RegisteredHotkeys(load=lambda: load_registered_hotkeys(args.netuid))
        archives = R2PeriodArchives(guard=R2Archives(served=lambda: (args.task_id,), served_only=True))
    uvicorn.run(build_market(args, archives=archives, registered=registered), host=args.host, port=args.port,
                log_level="info")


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
