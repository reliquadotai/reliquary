"""``python -m reliquary.tinker_market serve|mine``: a ``tinker:<base>`` market and its miners.

``serve`` runs the market alone (the lab's end-to-end test; on the platform the controller mounts the same router):
every hotkey admitted, verdicts appended as JSON lines to ``--verdicts``. ``mine`` runs one miner: a vLLM engine on
the base model with multi-LoRA, the wallet's hotkey signing its requests.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path


def serve(args) -> None:
    import uvicorn
    from fastapi import FastAPI

    from reliquary.tinker_market.jobs import JobBoard
    from reliquary.tinker_market.routes import build_router

    token = os.environ["RELIQUARY_TINKER_MARKET_TOKEN"]
    board = JobBoard(vocab_size=args.vocab_size, lease_s=args.lease_s)
    out = Path(args.verdicts)

    def record(rows: list[dict]) -> None:
        with out.open("a") as handle:
            for row in rows:
                handle.write(json.dumps(row | {"received": time.time()}) + "\n")

    app = FastAPI()
    app.include_router(build_router(board, gateway_token=token, validator_hotkey=args.validator_hotkey,
                                    on_verdicts=record, verify=not args.no_verify))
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
    s.add_argument("--verdicts", default="tinker-verdicts.jsonl")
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
