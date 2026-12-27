"""``python -m reliquary.tinker_market serve|mine``: a ``tinker:<base>`` market and its miners.

``serve`` runs the market of one task on the corpus pay path (``ledger.py``): miners admitted when registered on
``--netuid`` and not banned in the job's miners document, paid samples written as the job's verdicts, each closed
period settled by ``CorpusPeriodSettler`` into the task's period archive. ``--admit-all`` (the lab): every hotkey
admitted, nothing written or paid. ``mine`` runs one miner: a vLLM engine on the base model with multi-LoRA, the
wallet's hotkey signing its requests. ``gateway`` runs a Tinker order's gateway pod (``gateway_pod.py``).
"""
from __future__ import annotations

import argparse
import hashlib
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


# A base market reads each order's miners document on its own loop, and a miner's call answers from the last one read, up
# to this old (2026-12-27: read by the calls, one order after the other, they held every miner's for 10 to 20 s).
BAN_STALE_S = 120.0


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

    def banned_now(self, hotkey: str) -> bool | None:
        """``is_banned`` without waiting, from what ``read_bans`` last read; None past BAN_STALE_S."""
        from reliquary.corpus.audit_policy import effective_state

        state = self.miner_states.state_within(hotkey, BAN_STALE_S)
        return None if state is None else effective_state(state, self.clock(), self.params) == "banned"

    async def read_bans(self) -> None:
        """The miners document read again if it is older than a ban check allows."""
        from reliquary.validator.corpus_validator import BAN_CHECK_MAX_AGE_SECONDS

        await self.miner_states.state_at_most("", BAN_CHECK_MAX_AGE_SECONDS)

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
        config = {"task_id": task.task_id, "model_id": task.model_id, "model_revision": task.model_revision,
                  "max_lora_rank": task.max_lora_rank, "eos_token_id": task.eos_token_id,
                  "api_key_sha256s": self.api_key_sha256s()}
        lora = (task.params.get("training_order") or {}).get("lora")
        if isinstance(lora, dict) and lora.get("vision"):
            config["vision"] = True             # a managed order on an image env: the gateway trains images
        return config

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


def mine(args) -> None:
    import bittensor as bt

    from reliquary.miner.vllm_generation import VLLMRolloutGenerator
    from reliquary.tinker_market.miner import AdapterCache, TinkerMiner

    wallet = bt.Wallet(name=args.wallet_name, hotkey=args.wallet_hotkey)
    generator = VLLMRolloutGenerator(args.model, max_model_len=args.max_model_len, max_num_seqs=args.max_num_seqs,
                                     gpu_memory_utilization=args.gpu_memory_utilization, max_loras=args.max_loras,
                                     max_lora_rank=args.max_lora_rank, images=args.max_images)
    miner = TinkerMiner(market_url=args.market_url, hotkey=wallet.hotkey.ss58_address,
                        sign=lambda binding: wallet.hotkey.sign(binding).hex(),
                        validator_hotkey=args.validator_hotkey, generator=generator,
                        cache=AdapterCache(Path(args.adapter_dir), max_adapters=args.max_adapters_on_disk),
                        eos_ids=[int(x) for x in args.eos_ids.split(",")], max_jobs=args.max_jobs,
                        max_images=args.max_images)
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
    m.add_argument("--max-images", type=int, default=0)
    m.add_argument("--max-lora-rank", type=int, default=32)
    m.add_argument("--max-jobs", type=int, default=32)
    m.add_argument("--max-model-len", type=int, default=16384)
    m.add_argument("--max-num-seqs", type=int, default=256)
    m.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    sub.add_parser("gateway", help="a Tinker order's gateway pod (gateway_pod.py: its variables)")
    args = parser.parse_args(argv)
    {"mine": mine, "gateway": gateway}[args.command](args)


if __name__ == "__main__":
    main()
