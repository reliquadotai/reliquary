"""Weight-only validator — reads R2 archives, submits weights on-chain.

No model, no HTTP server, no HF writes. Meant to be run alongside a
trainer validator; any number of weight-only nodes can participate and
all submit consistent weights because they read the same R2 archives.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Mapping
from typing import Any

from reliquary.constants import (
    EMA_ALPHA,
    EPOCH_SUBMIT_LEAD_BLOCKS,
    MIN_INCENTIVE_RAMP_START,
    MIN_INCENTIVE_SHARE,
    POLL_INTERVAL_SECONDS,
)
from reliquary.infrastructure import chain, storage
from reliquary.infrastructure.task_registry_store import read_registry
from reliquary.validator.task_config import legacy_registry_fallback

# EMA history depth — number of past windows replayed to compute miner
# scores. Independent of the on-chain tempo: 72 windows ≈ ~6 hours on a
# typical cadence, enough to smooth out per-window noise.
ROLLING_WINDOWS_HISTORY = 72

logger = logging.getLogger(__name__)

# What replay fetches of a service (v2) archive on top of the three legacy fields. ``batch`` is
# needed because the money is recomputed from the paid rows; the cooldown advice, the recomputed
# delta, the context and the archive's own ``randomness`` are deliberately NOT read.
# Per-row projection of ``batch`` applied while the archive is decoded (settlement's ``_count_rows``
# reads exactly these keys): no prompt, ground truth or rollout is ever retained.
SERVICE_ROW_FIELDS = {"batch": ("hotkey", "env_name", "prompt_idx")}
# Maps replay reads as numbers: bounded while decoded (storage.list_recent_datasets), a map that is not
# {short str: number} with at most 10 000 entries drops its archive (the consumer refuses ``None``).
SERVICE_NUMBER_MAPS = ("service_pools_by_environment", "service_scale_by_environment")
SERVICE_NESTED_NUMBER_MAPS = ("service_training_by_environment", "service_exploration_by_environment")
SERVICE_ARCHIVE_FIELDS = ("batch", "service_payment_policy", "service_order_sha256", "service_schedule",
                          "service_schedule_sha256", "service_pools_by_environment", "service_picks_target",
                          "service_batch_slots", "service_training_by_environment",
                          "service_exploration_by_environment", "service_scale_by_environment")


class _ReadOnce:
    """Period archives read once per weight-set: the task pay and the fixed share read the same documents."""

    def __init__(self, inner) -> None:
        self._inner, self._lists, self._docs = inner, {}, {}

    async def list(self, task_id):
        if task_id not in self._lists:
            self._lists[task_id] = await self._inner.list(task_id)
        return self._lists[task_id]

    async def read(self, task_id, work, entry):
        key = (task_id, work, entry)
        if key not in self._docs:
            self._docs[key] = await self._inner.read(task_id, work, entry)
        return self._docs[key]


class WeightOnlyValidator:
    """Lightweight validator that only sets weights.

    Each subnet epoch (anchored on subtensor.blocks_until_next_epoch):
      1. Read last K archives from R2
      2. Replay EMA update
      3. Submit weights on-chain via chain.set_weights

    All validators of a netuid hit the same epoch boundary, so they submit
    inside a shared ~EPOCH_SUBMIT_LEAD_BLOCKS-block window and converge to
    identical weights from the deterministic EMA replay.

    A freshly-booted validator submits when chain rate limits permit, then
    joins the synced cadence. Remote signer attempts survive controller restarts.

    No local state: every submit recomputes from scratch.
    """

    def __init__(self, wallet, netuid: int, *, signer_client: Any | None = None) -> None:
        self.wallet = wallet
        self.netuid = netuid
        self.signer_client = signer_client
        self.validator_hotkey = str(wallet.hotkey.ss58_address)
        self._last_submit_epoch: int | None = None
        self._active_submit_epoch: int | None = None
        self._bootstrap_pending = True
        # When the last submit_once started: the instant its weights replay, and its marker's period.
        self._attempt_now: float | None = None

    async def run(self) -> None:
        """Poll the epoch boundary and submit weights once per epoch.

        Owns its own polling ``AsyncSubtensor``; closes and replaces it on
        any chain-call timeout so a wedged WebSocket can't permanently
        stall the loop. The trainer service runs on a separate subtensor,
        so neither side can poison the other's connection state.
        """
        from reliquary.signer.backend import weights_submission_wait_blocks

        logger.info(
            "Weight-only validator started (netuid=%d, hotkey=%s)",
            self.netuid, self.validator_hotkey,
        )
        subtensor = None
        try:
            while True:
                try:
                    if subtensor is None:
                        subtensor = await chain.get_subtensor()
                    # Read the head once and pin the epoch calculation to that
                    # block. Separate head reads can straddle a boundary and
                    # manufacture a second epoch id for the same epoch.
                    current_block = await chain.get_current_block(subtensor)
                    blocks_until = await chain.blocks_until_next_epoch(
                        subtensor, self.netuid, block=current_block,
                    )
                    if blocks_until is None:
                        logger.warning("blocks_until_next_epoch returned None — retrying")
                        await asyncio.sleep(POLL_INTERVAL_SECONDS)
                        continue
                    # Stable per-epoch identifier: the absolute block number of the
                    # next epoch boundary stays constant for every poll inside the
                    # current epoch (current_block + blocks_until is invariant).
                    current_epoch_id = current_block + blocks_until

                    if self.signer_client is not None:
                        self._last_submit_epoch = await self.signer_client.last_weight_epoch()
                    if (
                        self._last_submit_epoch is not None
                        and self._last_submit_epoch >= current_epoch_id
                    ):
                        await asyncio.sleep(POLL_INTERVAL_SECONDS)
                        continue

                    # Restart catch-up still waits for an unattempted epoch and
                    # chain eligibility; a consumed epoch must not turn it into
                    # another full epoch of delay before the first refresh.
                    bootstrap = self._bootstrap_pending
                    in_lead_window = blocks_until <= EPOCH_SUBMIT_LEAD_BLOCKS
                    if not bootstrap and not in_lead_window:
                        await asyncio.sleep(POLL_INTERVAL_SECONDS)
                        continue

                    wait_blocks = await weights_submission_wait_blocks(
                        subtensor, self.netuid, self.validator_hotkey,
                        block=current_block,
                    )
                    if wait_blocks:
                        logger.info(
                            "Weight submission deferred: epoch=%d snapshot_block=%d "
                            "retry_after_blocks=%d",
                            current_epoch_id, current_block, wait_blocks,
                        )
                        await asyncio.sleep(POLL_INTERVAL_SECONDS)
                        continue

                    self._active_submit_epoch = current_epoch_id
                    try:
                        submitted = await self.submit_once()
                    except Exception:
                        self._record_no_new_vector(current_epoch_id, now=self._attempt_now)
                        raise
                    if not submitted:
                        self._record_no_new_vector(current_epoch_id, now=self._attempt_now)
                    self._last_submit_epoch = current_epoch_id
                    self._bootstrap_pending = False
                    logger.info(
                        "Weight epoch attempt: epoch=%d snapshot_block=%d "
                        "blocks_until=%d success=%s bootstrap=%s",
                        current_epoch_id,
                        current_block,
                        blocks_until,
                        submitted,
                        bootstrap,
                    )
                    if not submitted:
                        logger.warning(
                            "set_weights attempt for epoch %d failed; "
                            "waiting for the next epoch before retry",
                            current_epoch_id,
                        )
                except asyncio.CancelledError:
                    raise
                except asyncio.TimeoutError:
                    logger.warning(
                        "substrate call timed out — recycling polling subtensor",
                    )
                    await chain.close_subtensor(subtensor)
                    subtensor = None
                    await asyncio.sleep(POLL_INTERVAL_SECONDS)
                except Exception:
                    logger.exception("weight-only loop iteration failed")
                    await asyncio.sleep(POLL_INTERVAL_SECONDS)
        finally:
            await chain.close_subtensor(subtensor)

    async def submit_once(self, *, epoch_id: int | None = None) -> bool:
        """Run one set_weights cycle: read R2 archives → replay EMA → submit
        on-chain. Returns True iff the chain accepted the extrinsic.

        Opens its own short-lived subtensor for the heavy metagraph +
        ``set_weights`` calls, then closes it. Keeps the polling subtensor
        clean: a hung extrinsic or stalled metagraph here cannot leak
        WebSocket state back into the main loop, and a poisoned polling
        connection cannot stall a submission. We open many of these per
        day (one per epoch), and ``initialize`` is cheap (~0.5s).
        """
        self._attempt_now = time.time()
        from reliquary.constants import FIXED_SHARE_ACTIVATION_BLOCK as _fixed_from
        from reliquary.constants import fixed_share_at

        # The epoch the weights are for (``run`` sets it): the fixed share is on from its activation block.
        epoch_block = epoch_id if epoch_id is not None else getattr(self, "_active_submit_epoch", None)
        if epoch_block is None and _fixed_from is not None:
            # Without an epoch the share would be off while #598's collector tier reads the metagraph block, so the
            # collector could take the fixed share's 10 %: a vector no other validator sets. Never submitted.
            logger.error("No epoch id: cannot tell whether the fixed share (from block %d) is on; abstaining",
                         _fixed_from)
            return False
        try:
            declared, _ = await read_registry()
        except Exception:
            logger.exception("Task registry unreadable; abstaining from this epoch")
            return False

        by_task: dict[str, list[dict]] = {}
        try:
            windows_by_task: dict[str, list[int]] = {}
            for task_id in await storage.list_task_ids(strict=True):
                windows = await storage.list_all_window_keys(task_id=task_id, strict=True)
                if windows:
                    windows_by_task[task_id] = windows
            # ONE horizon, taken across every task, not each task's own last
            # window. Anchoring per task hands a task that stopped producing
            # its own final 216 windows forever, so its EMA is recomputed at
            # full strength and retirement never decays anything. With a
            # single task the global maximum IS its own maximum, so `default`
            # alone reads exactly the same archives as before.
            horizon = max(
                (max(w) for w in windows_by_task.values()), default=0
            ) + 1
            for task_id in windows_by_task:
                if self._is_corpus_task(declared.get(task_id)):
                    # A corpus task is paid by period only: the window archives
                    # it wrote before stay in place, unread. They still count in
                    # the horizon above, so RL reads exactly what it read.
                    continue
                from reliquary.shared.task_registry import MECHANISM_SERVICE_RL
                fields = ("window_start", "window_status", "rewards_by_hotkey")
                if getattr(declared.get(task_id), "mechanism", None) == MECHANISM_SERVICE_RL:
                    fields += SERVICE_ARCHIVE_FIELDS
                extra = {}
                if fields != ("window_start", "window_status", "rewards_by_hotkey"):
                    # v2 service task only: keep no rollout data, replay counts rows by these keys.
                    extra["row_fields"] = SERVICE_ROW_FIELDS
                    extra["number_map_fields"] = SERVICE_NUMBER_MAPS
                    extra["nested_number_map_fields"] = SERVICE_NESTED_NUMBER_MAPS
                archives = await storage.list_recent_datasets(
                    current_window=horizon,
                    n=ROLLING_WINDOWS_HISTORY * 3,
                    strict=True,
                    task_id=task_id,
                    # The replay reads only these; the task comes from the R2 prefix.
                    fields=fields,
                    **extra,
                )
                expected_windows = {
                    w for w in windows_by_task[task_id]
                    if horizon - ROLLING_WINDOWS_HISTORY * 3 <= w < horizon
                }
                if not expected_windows.issubset({a["window_start"] for a in archives}):
                    logger.error("Listed window archives missing; abstaining from this epoch")
                    return False
                # A task whose last window fell out of the shared horizon
                # contributes nothing, and must not be counted as an
                # archived task either.
                if archives:
                    by_task[task_id] = archives
        except Exception:
            # Never submit a vector reconstructed from partially read history.
            logger.exception("Archive read failed; abstaining from this epoch")
            return False
        fixed_share = fixed_share_at(_fixed_from, epoch_block)
        fixed: dict[str, float] = {}
        weight_period = None
        try:
            if fixed_share <= 0.0:
                periods = await self._period_weights(declared)
            else:
                from reliquary.infrastructure.corpus_period_store import R2PeriodArchives
                from reliquary.infrastructure.task_registry_store import read_token_weights
                from reliquary.validator import corpus_periods as cp
                from reliquary.validator.corpus_period_settlement import _drand_genesis

                # One instant and one read of each archive for the task pay and the fixed share.
                period_archives, now, genesis = _ReadOnce(R2PeriodArchives()), self._attempt_now, _drand_genesis()
                periods = await self._period_weights(declared, archives=period_archives, now=now, genesis=genesis)
                # The table is read only if an archive predates frozen weights.
                split = await self._fixed_share_split(declared, share=fixed_share, table=read_token_weights,
                                                      archives=period_archives, now=now, genesis=genesis)
                weight_period = cp.period_of(now, genesis)
                fixed = cp.replay(split, weight_period)
        except Exception:
            # A period task's pay unreadable: a vector without it would hand its
            # share to nobody this epoch and look confident doing so.
            logger.exception("Period-settled pay unreadable; abstaining from this epoch")
            return False
        if not by_task and not periods and not fixed:
            logger.info("No archives yet; nothing to submit")
            return False
        undeclared = self._undeclared_tasks(by_task, declared)
        if undeclared:
            if legacy_registry_fallback(declared, by_task):
                # No registry object yet. The legacy task predates it and the
                # startup path admits it for the same reason; abstaining here
                # would stop paying everyone instead of protecting anyone.
                logger.warning(
                    "No task registry in R2; paying the legacy task alone. "
                    "Declare it with `reliquary tasks create` to enable the "
                    "cross-task check."
                )
            else:
                logger.error(
                    "Tasks %s have archives but are not declared in the "
                    "registry; abstaining rather than paying under unknown "
                    "rules",
                    undeclared,
                )
                return False

        archives = self._merge_archives(by_task)
        from reliquary.shared.task_registry import MECHANISM_SERVICE_RL
        try:
            archives = self._validated_service_archives(archives, declared)
        except ValueError as exc:  # only an unusable registry entry/contract; bad archives are dropped inside
            logger.error("Service task registry entry unusable (%s); abstaining from weights", exc)
            return False
        logger.info(
            "Replaying %d archives across %d task(s): %s",
            len(archives), len(by_task), ", ".join(sorted(by_task)),
        )
        # The floor runs inside _replay_ema, per task: a hotkey's share is
        # measured against its own task, and what it cuts stays in that task.
        overflow: dict[str, float] = {}
        ema = self._replay_ema(
            archives,
            caps=self._caps_by_task(declared),
            floors=self._floors_by_task(declared),
            periods=periods,
            period_caps=self._period_caps_by_task(declared),
            service_tasks=frozenset(str(task_id) for task_id, entry in declared.items()
                                    if getattr(entry, "mechanism", None) == MECHANISM_SERVICE_RL),
            **({"fixed_share": fixed_share, "overflow": overflow} if fixed_share > 0.0 else {}),
        )
        miner_weights = dict(ema)

        subtensor = await chain.get_subtensor()
        try:
            previous_epoch = self._active_submit_epoch
            if epoch_id is not None:
                self._active_submit_epoch = int(epoch_id)
            try:
                if fixed_share > 0.0:
                    submitted = await self._submit_weights(subtensor, miner_weights, fixed_weights=fixed,
                                                           fixed_share=fixed_share)
                else:
                    submitted = await self._submit_weights(subtensor, miner_weights)
            finally:
                self._active_submit_epoch = previous_epoch
            if fixed_share > 0.0:
                try:
                    await self._record_overflow(subtensor, epoch_block, overflow, submitted=submitted,
                                                weight_period=weight_period)
                except Exception:  # the weights are set: never retried for the list
                    logger.exception("overflow list of epoch %s not recorded", epoch_block)
        finally:
            await chain.close_subtensor(subtensor)
        return submitted

    @staticmethod
    async def _record_overflow(subtensor, epoch_block: int | None, overflow: Mapping[str, float], *,
                               submitted: bool, weight_period: int | None = None) -> str | None:
        """The manual payout list of one epoch: per hotkey, what the clamp to 1 - FIXED_SHARE cut from its
        tasks' weight (pool share), and that in alpha at the miners' current emission per epoch (None when the
        chain read fails). Written to ``$RELIQUARY_STATE_DIR/weight-overflow/<epoch block>.json`` when the
        weights were submitted (an empty list too: every active epoch has its file), logged either way.
        ``weight_period``: the period the weights replayed (``ledger reconcile`` keys the cut by it). The path,
        or None."""
        import json

        from reliquary.constants import BLOCK_TIME_SECONDS
        from reliquary.validator import corpus_periods as cp

        per_epoch = None
        try:
            per_epoch = float((await chain.miner_alpha_per_block(subtensor))["miner_alpha_per_block"]) * (
                cp.PERIOD_SECONDS / BLOCK_TIME_SECONDS)
        except Exception as exc:  # noqa: BLE001 -- the list keeps its pool shares
            logger.warning("overflow: the miners' emission is unreadable (%r); alpha left out", exc)
        cut = {hk: {"pool_share": v, "alpha": None if per_epoch is None else v * per_epoch}
               for hk, v in sorted(overflow.items()) if v > 0}
        document = {"epoch_block": epoch_block, "submitted": submitted, "weight_period": weight_period,
                    "miner_alpha_per_epoch": per_epoch,
                    "pool_share": math.fsum(c["pool_share"] for c in cut.values()), "hotkeys": cut}
        if cut:
            logger.warning("overflow (manual payout) epoch %s: %s", epoch_block,
                           json.dumps(document, sort_keys=True))
        if not submitted or epoch_block is None:
            return None
        return WeightOnlyValidator._write_overflow_file(epoch_block, document)

    @staticmethod
    def _write_overflow_file(epoch_block: int, document: Mapping) -> str | None:
        import json
        import os

        directory = os.path.join(os.environ.get("RELIQUARY_STATE_DIR", "/root/reliquary/state"), "weight-overflow")
        try:
            os.makedirs(directory, exist_ok=True)
            path = os.path.join(directory, f"{int(epoch_block)}.json")
            with open(path + ".tmp", "w", encoding="utf-8") as handle:
                json.dump(document, handle, sort_keys=True, indent=1)
            os.replace(path + ".tmp", path)
        except OSError as exc:
            logger.error("overflow list of epoch %s not written: %r", epoch_block, exc)
            return None
        return path

    @staticmethod
    def _record_no_new_vector(epoch_block: int, *, now: float | None = None) -> str | None:
        """An epoch whose weight-set abstained or failed, with the fixed share on: a marker in the overflow list
        that this validator's previous vector stands, so its last list still holds for this epoch
        (``ledger.reconcile.load_overflow`` carries it forward). ``now``: when that attempt started, so the
        marker names the period its weights would have replayed. Never raises."""
        from reliquary.constants import FIXED_SHARE_ACTIVATION_BLOCK as _fixed_from
        from reliquary.constants import fixed_share_at
        from reliquary.validator import corpus_periods as cp
        from reliquary.validator.corpus_period_settlement import _drand_genesis

        try:
            if fixed_share_at(_fixed_from, epoch_block) <= 0.0:
                return None
            document = {"epoch_block": int(epoch_block), "submitted": False, "previous_vector_stands": True,
                        "weight_period": cp.period_of(time.time() if now is None else now, _drand_genesis())}
            logger.warning("overflow: no new vector for epoch %s; the previous one stands", epoch_block)
            return WeightOnlyValidator._write_overflow_file(int(epoch_block), document)
        except Exception:  # noqa: BLE001 -- a marker never stops the loop
            logger.exception("overflow marker of epoch %s not written", epoch_block)
            return None

    @staticmethod
    def _validated_service_archives(archives: list[dict], declared: Mapping[str, Any], *,
                                    geometry: tuple[int, int] | None = None) -> list[dict]:
        """Legacy archives untouched; each v2 service archive validated and reduced to the
        fields replay pays from, with ``rewards_by_hotkey`` REPLACED by the recomputed map.

        ``geometry`` is ``(picks_target, batch_slots)``, the protocol's unless a test gives one. The
        task cap is the registry's, not the runtime self-check's 1.0. An unusable registry entry,
        contract or cap raises ``SettlementError`` (a ``ValueError``; the caller abstains). An archive
        that fails validation is DROPPED (pays nothing, logged at error, ruling R27): only that
        (task, window); legacy archives never reach this handling. A window present twice for
        one service task keeps ONE archive (the smallest canonical JSON, a rule every validator
        applies alike) and logs it; they are never summed. An aborted archive pays nothing at all
        (``_replay_ema`` skips it); a non-aborted archive with neither paid rows nor exploration
        pays nothing and is logged. Aborted status is self-declared: no independent signal exists
        in the archive stream today.
        """
        from reliquary.protocol.release_contract import canonical_json_bytes
        from reliquary.protocol.service_contract import ServiceContract
        from reliquary.services.settlement import SettlementError, service_archive_rewards
        from reliquary.shared.task_registry import MECHANISM_SERVICE_RL

        def is_service(archive) -> bool:
            return getattr(declared.get(archive.get("task_id")), "mechanism", None) == MECHANISM_SERVICE_RL

        if geometry is None:
            from reliquary.services.runtime import protocol_slot_geometry
            geometry = protocol_slot_geometry()
        picks, slots = geometry
        refusals = (ValueError, ArithmeticError, RecursionError, TypeError, KeyError, AttributeError)

        def drop(archive, reason, exc: BaseException | None = None) -> None:
            # R27: a bad v2 archive is treated as aborted (pays nothing); every validator sees the
            # same archives, so the drop is deterministic and the unpaid remainder burns as today.
            # A TypeError/KeyError/AttributeError (also as the cause of the SettlementError that wraps
            # it) is a code-shaped fault, not a plain refusal: its traceback is logged in full.
            cause = exc if isinstance(exc, (TypeError, KeyError, AttributeError)) else getattr(exc, "__cause__", None)
            detail = cause if isinstance(cause, (TypeError, KeyError, AttributeError)) else None
            logger.error("service task %s window %s dropped from weight replay: %s",
                         archive.get("task_id"), archive.get("window_start"), reason,
                         exc_info=detail)

        chosen: dict[tuple[str, int], dict] = {}
        poisoned: set[tuple[str, int]] = set()
        out: list[dict] = []
        seen_windows: dict[str, int] = {}
        for archive in archives:
            if not is_service(archive):       # legacy guard: never reaches the drop handling below
                out.append(archive)
                continue
            seen_windows[str(archive.get("task_id"))] = seen_windows.get(str(archive.get("task_id")), 0) + 1
            try:
                key = (str(archive["task_id"]), int(archive["window_start"]))
            except refusals as exc:
                drop(archive, f"no usable window ({type(exc).__name__})", exc)
                continue
            if key in poisoned:
                continue
            if key not in chosen:
                chosen[key] = archive
                continue
            # A real duplicate: the canonical JSON is needed only here, to keep the same one everywhere.
            logger.warning("service task %s window %d has several archives; keeping one deterministically",
                           key[0], key[1])
            try:
                rank, held = canonical_json_bytes(archive), canonical_json_bytes(chosen[key])
            except refusals as exc:
                # Either copy unrankable: drop the window whichever copy came first (order-free).
                drop(archive, f"duplicate archives, one not canonical JSON ({type(exc).__name__})", exc)
                del chosen[key]
                poisoned.add(key)
                continue
            if rank < held:
                chosen[key] = archive
        contracts: dict[str, tuple[Any, float]] = {}
        for (task_id, _), archive in chosen.items():
            if task_id in contracts:
                continue
            entry = declared[task_id]
            try:
                contracts[task_id] = (ServiceContract.from_dict(entry.service_contract), float(entry.params["cap"]))
            except (ValueError, TypeError, KeyError, AttributeError, ArithmeticError) as exc:
                raise SettlementError("service task has no usable contract or cap") from exc
            if not 0 < contracts[task_id][1] <= 1:     # NaN fails too; a registry fault, not an archive's
                raise SettlementError("service task has no usable contract or cap")
        for archive in chosen.values():
            contract, cap = contracts[archive["task_id"]]
            aborted = archive.get("window_status") == "aborted"
            if aborted:
                rewards = {}      # pays nothing: no recomputation (M1)
            else:
                try:
                    rewards = service_archive_rewards(archive, contract, cap=cap, picks_target=picks,
                                                      batch_slots=slots)
                except refusals as exc:
                    drop(archive, f"{type(exc).__name__}: {exc}", exc)
                    continue
                if not archive.get("batch") and not archive.get("service_exploration_by_environment"):
                    logger.warning("service task %s window %s paid nothing (no batch, no exploration)",
                                   archive["task_id"], archive["window_start"])
            out.append({"task_id": archive["task_id"], "window_start": int(archive["window_start"]),
                        "window_status": "aborted" if aborted else archive.get("window_status", "completed"),
                        "rewards_by_hotkey": rewards})
        kept = {str(row["task_id"]) for row in out if is_service(row)}
        for task_id in sorted(set(seen_windows) - kept):
            # Every window of the task dropped: the whole task pays nothing this epoch. One line, so the
            # operator sees it without reading each drop above.
            logger.error("service task %s: EVERY one of its %d archived v2 window(s) was dropped from weight "
                         "replay; the task pays nothing this epoch", task_id, seen_windows[task_id])
        return sorted(out, key=lambda r: (int(r["window_start"]), str(r.get("task_id", ""))))

    @staticmethod
    async def _period_weights(declared: Mapping[str, Any], *, archives=None,
                              now: float | None = None,
                              genesis: float | None = None) -> dict[str, dict[str, float]]:
        """Each period-settled task's weights at the current drand period: its
        archives that entered within the replay depth, decayed once per period
        (design 2026-10-03). Window archives never hold these tasks' pay.

        Each archive is held to the cap it was settled under, never past the
        highest cap the registry gave the task (``cp.pay_ceiling``), not to
        the cap the task has now: the current cap governs the periods still to
        be worked (the settler pays them under it), so lowering it, to 0 when
        the job is finished, lets what was earned run out. Each archive is one
        period's pay, and ``_replay_ema`` bounds the task at
        ``CATCHUP_ENTRIES`` such caps on that ground. An archive moved to an
        earlier entry (``replaces_entry_period``,
        scripts/requeue_period_archives.py) hides the one it replaces, should
        that one still be listed.

        A task paid by the collector (``payout_rail: collector``) gets no
        weight for its archives of work periods from ``payout_rail_from`` on:
        the payer pays those from the collector's stake, and their share goes
        where every unpaid share goes."""
        from reliquary.shared.task_registry import payout_rail_from
        from reliquary.validator import corpus_periods as cp

        tasks = sorted(str(t) for t, e in (declared or {}).items() if cp.is_period_task(e))
        collector_from = {str(t): payout_rail_from(getattr(e, "params", None))
                          for t, e in (declared or {}).items() if cp.is_period_task(e)}
        if not tasks:
            return {}
        if archives is None:
            from reliquary.infrastructure.corpus_period_store import R2PeriodArchives

            archives = R2PeriodArchives()
        if genesis is None:
            from reliquary.validator.corpus_period_settlement import _drand_genesis

            genesis = _drand_genesis()
        current = cp.period_of(time.time() if now is None else now, genesis)
        ceilings = WeightOnlyValidator._period_caps_by_task(declared)
        weights: dict[str, dict[str, float]] = {}
        for task_id in tasks:
            start = collector_from.get(task_id)
            ceiling = ceilings.get(task_id)
            docs = []
            for work, entry, doc in await WeightOnlyValidator._entered_archives(
                    archives, task_id, current, keep=lambda work, _entry: start is None or work < start):
                rewards = {str(hk): float(v) for hk, v in
                           (doc.get("rewards_by_hotkey") or {}).items()}
                paid = sum(rewards.values())
                cap = cp.archive_bound(doc.get("cap"), ceiling)
                if cap is not None and paid > cap * (1 + 1e-9):
                    logger.warning("period archive %s %d-%d pays %.4f over its cap %.4f; "
                                   "scaled down", task_id, work, entry, paid, cap)
                    rewards = ({} if cap <= 0 else
                               {hk: v * cap / paid for hk, v in rewards.items()})
                docs.append({"entry_period": entry, "rewards_by_hotkey": rewards})
            replayed = cp.replay(docs, current)
            if replayed:
                weights[task_id] = replayed
        return weights

    @staticmethod
    async def _entered_archives(archives, task_id: str, current: int, *, keep=None,
                                depth: int | None = None) -> list[tuple[int, int, Mapping]]:
        """``(work, entry, document)`` of each of the task's period archives entered within the replay depth
        (``depth`` periods back, default ``REPLAY_DEPTH``) and passing ``keep(work, entry)``, those another
        archive replaces left out. Unreadable raises."""
        from reliquary.validator import corpus_periods as cp

        depth = cp.REPLAY_DEPTH if depth is None else int(depth)
        listed = await archives.list(task_id)
        keys = [(work, entry) for work, entry in listed
                if 0 <= current - entry <= depth and (keep is None or keep(work, entry))]
        # A key that may have been replaced: an earlier entry of its work
        # period exists. Those earlier archives are read to find out.
        entries_of: dict[int, list[int]] = {}
        for work, entry in listed:
            entries_of.setdefault(work, []).append(entry)
        read: dict[tuple[int, int], Mapping] = {}

        async def doc_of(work, entry):
            if (work, entry) not in read:
                doc = await archives.read(task_id, work, entry)
                if doc is None:
                    raise RuntimeError(f"period archive {task_id} {work}-{entry} "
                                       "listed but unreadable")
                read[(work, entry)] = doc
            return read[(work, entry)]

        replaced: set[tuple[int, int]] = set()
        for work, entry in keys:
            for earlier in entries_of[work]:
                if earlier < entry:
                    moved = (await doc_of(work, earlier)).get("replaces_entry_period")
                    if moved is not None and int(moved) == entry:
                        replaced.add((work, entry))
        return [(work, entry, await doc_of(work, entry)) for work, entry in keys if (work, entry) not in replaced]

    @staticmethod
    async def _fixed_share_split(declared: Mapping[str, Any], *, share: float, table, archives=None,
                                 jobs=None, now: float | None = None,
                                 genesis: float | None = None, depth: int | None = None) -> list[dict]:
        """The fixed share of each period within the replay depth, as archives ``cp.replay`` pays:
        ``{"entry_period", "rewards_by_hotkey"}``, ``share`` split by the weighted tokens of every period task's
        archives entered in that period (a record counts once its archive settles, after its audit hold), on
        every rail, the collector's included. A period with no weighted token has no entry: its share burns.

        An archive's weighted tokens are the ones frozen in it at settlement (``weighted_tokens_by_hotkey``,
        beside the ``token_weight`` used): a later table never moves a settled period's split. An archive whose
        ``token_weight`` has no weight (no table entry at settlement, or the table unreadable then) counts nothing. Only an archive written
        before the key existed is weighed now: ``tokens_by_hotkey`` x its job's checkpoint
        (``checkpoint_repo@checkpoint_revision``) in the published ``table``, logged; no Hub read, no formula, and
        a task with no job or an unweighed checkpoint is left out, logged. ``jobs(job_id)`` reads a job (default:
        the job store). ``table`` is the table, or an async reader of it, called only when such an archive is
        found (once). ``depth``: how many periods back (default ``REPLAY_DEPTH``; ``ledger report`` reads a
        whole window)."""
        from reliquary.shared.token_weights import checkpoint_key
        from reliquary.validator import corpus_periods as cp

        tasks = sorted(str(t) for t, e in (declared or {}).items() if cp.is_period_task(e))
        if not tasks or share <= 0.0:
            return []
        if archives is None:
            from reliquary.infrastructure.corpus_period_store import R2PeriodArchives

            archives = R2PeriodArchives()
        if jobs is None:
            from reliquary.infrastructure.corpus_job_store import read_job

            async def jobs(job_id):
                return (await read_job(job_id))[0]
        if genesis is None:
            from reliquary.validator.corpus_period_settlement import _drand_genesis

            genesis = _drand_genesis()
        current = cp.period_of(time.time() if now is None else now, genesis)
        weighted: dict[int, dict[str, float]] = {}
        def add(entry: int, counts: Mapping, weight: float) -> None:
            into = weighted.setdefault(int(entry), {})
            for hotkey, count in counts.items():
                if (isinstance(count, bool) or not isinstance(count, (int, float)) or not math.isfinite(count)
                        or count <= 0):
                    continue
                into[str(hotkey)] = into.get(str(hotkey), 0.0) + float(count) * weight

        for task_id in tasks:
            legacy = []
            for work, entry, doc in await WeightOnlyValidator._entered_archives(archives, task_id, current,
                                                                                depth=depth):
                if "token_weight" in doc:
                    frozen = doc.get("weighted_tokens_by_hotkey")
                    if isinstance(frozen, Mapping):
                        add(entry, frozen, 1.0)
                    else:
                        logger.info("fixed share: archive %s %d-%d had no token weight at settlement (%s); "
                                    "left out", task_id, work, entry, doc.get("token_weight"))
                    continue
                tokens = doc.get("tokens_by_hotkey")
                if isinstance(tokens, Mapping) and tokens:
                    legacy.append((work, entry, tokens))
            if not legacy:
                continue
            if callable(table):
                table = await table()
            job_id = getattr(declared[task_id], "job_id", None)
            job = await jobs(job_id) if job_id else None
            checkpoint = None if job is None else checkpoint_key(job.checkpoint_repo, job.checkpoint_revision)
            weight = None if checkpoint is None else table.weights.get(checkpoint)
            if weight is None:
                logger.error("fixed share: task %s (checkpoint %s) has no token weight in table v%d; its %d archive(s) "
                             "without frozen weights are left out of the split", task_id, checkpoint,
                             table.version, len(legacy))
                continue
            logger.warning("fixed share: task %s has %d archive(s) written before frozen weights; weighed at %.2f "
                           "from table v%d", task_id, len(legacy), weight, table.version)
            for _work, entry, tokens in legacy:
                add(entry, tokens, float(weight))
        docs = []
        for entry in sorted(weighted):
            total = math.fsum(weighted[entry].values())
            if total <= 0.0:
                continue
            docs.append({"entry_period": entry,
                         "rewards_by_hotkey": {hk: share * v / total for hk, v in sorted(weighted[entry].items())}})
        return docs

    @staticmethod
    def _is_corpus_task(entry) -> bool:
        from reliquary.shared.task_registry import MECHANISM_CORPUS_GENERATION

        return getattr(entry, "mechanism", None) == MECHANISM_CORPUS_GENERATION

    @staticmethod
    def _merge_archives(by_task: Mapping[str, list[dict]]) -> list[dict]:
        """One ordered stream out of every task's archives.

        Trusts the bucket key each archive was read under, not any
        ``task_id`` field in its body — the body can't forge which
        namespace an object physically lives in, and that's the only thing
        that should decide which task's decay clock and payout pool it
        joins.
        """
        merged = [
            {**archive, "task_id": task_id}
            for task_id, archives in by_task.items()
            for archive in archives
        ]
        return sorted(
            merged,
            key=lambda record: (int(record["window_start"]), str(record.get("task_id", ""))),
        )

    @staticmethod
    def _undeclared_tasks(by_task, declared) -> list[str]:
        """Archived tasks the registry does not know about."""
        return sorted(set(by_task) - set(declared))

    @staticmethod
    def _ramped_incentive(value: float, *, start: float, threshold: float) -> float:
        """How much of ``value`` a hotkey holding that share of the pool is paid.

        Linear ramp: nothing at or below ``start``, ``value`` in full at or
        above ``threshold``, and in between a fraction of ``value`` itself
        that grows linearly from 0 to 1 across the ramp -- replacing a hard
        cliff at ``threshold`` alone, which gives an infinite marginal return
        to crossing it and so pays miners to merge hotkeys.

        ``start == threshold`` collapses the ramp to zero width: every value
        is then either at/above it (paid in full) or below it (paid
        nothing), which is exactly today's cliff. Guarded explicitly so the
        division is never attempted for a zero- (or negative-) width ramp,
        even though that case cannot otherwise be reached with a validated
        ``start <= threshold``.
        """
        if value >= threshold:
            return value
        if start >= threshold or value < start:
            return 0.0
        return value * (value - start) / (threshold - start)

    @staticmethod
    def _apply_min_incentive_share(
        weights: Mapping[str, float], *, start: float, threshold: float
    ) -> dict[str, float]:
        """Ramp down hotkeys holding too small a share, and share their mass out.

        The floor reads each hotkey's share of the miner total, not its absolute
        weight, so a falling price never drops everyone under it; and the total is
        preserved, so only the price and the caps decide what burns.
        """
        total = math.fsum(weights.values())
        if total <= 0.0:
            return dict(weights)
        shares = {hotkey: value / total for hotkey, value in weights.items()}
        kept = {
            hotkey: WeightOnlyValidator._ramped_incentive(
                share, start=start, threshold=threshold
            )
            for hotkey, share in shares.items()
        }
        if all(kept[hotkey] == share for hotkey, share in shares.items()):
            return dict(weights)
        kept = {hotkey: share for hotkey, share in kept.items() if share > 0.0}
        kept_total = math.fsum(kept.values())
        if kept_total <= 0.0:
            # Filtering out every hotkey would switch payment off, not favour anyone.
            logger.warning(
                "Every hotkey holds less than %.4f of the miner total; "
                "paying the unfiltered weights",
                start,
            )
            return dict(weights)
        paid = {hotkey: total * share / kept_total for hotkey, share in kept.items()}
        # Rescaling can overshoot the total by a few ULPs; take them back from
        # the largest payment so the vector never sums past where it started.
        overshoot = math.fsum(paid.values()) - total
        if overshoot > 0.0:
            largest = max(paid, key=paid.__getitem__)
            paid[largest] -= overshoot
            while math.fsum(paid.values()) > total:
                paid[largest] = math.nextafter(paid[largest], 0.0)
        return paid

    @staticmethod
    def _floors_by_task(declared: Mapping[str, Any]) -> dict[str, tuple[float, float]]:
        """Each declared task's (ramp start, share) floor; the protocol's by default.

        A task that names only a share below the protocol's ramp start ramps
        from zero, so a declared floor is never raised by the default one.
        """
        floors: dict[str, tuple[float, float]] = {}
        for task_id, entry in (declared or {}).items():
            params = getattr(entry, "params", None)
            if not isinstance(params, Mapping) or "min_incentive_share" not in params:
                floors[str(task_id)] = (MIN_INCENTIVE_RAMP_START, MIN_INCENTIVE_SHARE)
                continue
            share = float(params["min_incentive_share"])
            default_start = MIN_INCENTIVE_RAMP_START if MIN_INCENTIVE_RAMP_START <= share else 0.0
            start = float(params.get("min_incentive_ramp_start", default_start))
            floors[str(task_id)] = (start, share)
        return floors

    @staticmethod
    def _caps_by_task(declared: Mapping[str, Any]) -> dict[str, float]:
        """The most each declared task may pay, keyed by task id.

        ``read_registry`` validates every entry before returning it, so a real
        registry always yields a finite numeric ``cap`` here. An entry that
        does not carry one is left out rather than assumed: an unclamped task
        still meets the global backstop below, whereas guessing a cap would
        invent a number nobody declared.
        """
        caps: dict[str, float] = {}
        for task_id, entry in (declared or {}).items():
            params = getattr(entry, "params", None)
            if not isinstance(params, Mapping):
                continue
            try:
                caps[str(task_id)] = float(params["cap"])
            except (KeyError, TypeError, ValueError):
                continue
        return caps

    @staticmethod
    def _period_caps_by_task(declared: Mapping[str, Any]) -> dict[str, float]:
        """Each period task's ``cp.pay_ceiling``: what one of its archives may
        pay, kept after its cap is lowered so the earned tail is not cut."""
        from reliquary.validator import corpus_periods as cp

        ceilings: dict[str, float] = {}
        for task_id, entry in (declared or {}).items():
            if not cp.is_period_task(entry):
                continue
            try:
                ceiling = cp.pay_ceiling(entry.params)
            except (TypeError, ValueError):
                continue
            if ceiling is not None:
                ceilings[str(task_id)] = ceiling
        return ceilings

    @staticmethod
    def _replay_ema(
        archives: list[dict],
        *,
        caps: Mapping[str, float] | None = None,
        floors: Mapping[str, tuple[float, float]] | None = None,
        periods: Mapping[str, Mapping[str, float]] | None = None,
        period_caps: Mapping[str, float] | None = None,
        service_tasks: frozenset[str] = frozenset(),
        fixed: Mapping[str, float] | None = None,
        fixed_share: float = 0.0,
        overflow: dict[str, float] | None = None,
    ) -> dict[str, float]:
        """Replay the per-window emission distribution into an EMA.

        Reads ``rewards_by_hotkey`` from each archive — the single source of
        truth for what each miner earned that window, computed by
        ``select_batch_and_distribute`` at seal time. The dict's values are
        already in units of ``pool`` (≤ 1.0 per window), so they map
        directly onto the EMA fraction with no further normalization.
        Explicit service tasks retain every positive fraction; historical
        tasks keep their pruning threshold even when their floor is zero.

        The field is deliberately mechanism-agnostic. Historical archives may
        contain same-prompt/boundary splits; auction-v2 archives contain one
        uniform share per proven winner. Replaying the authoritative field
        preserves both eras without asking weight-only nodes to reimplement
        selection.

        Archives may come from several tasks (see ``_merge_archives``). Each
        task replays on its own decay clock, independent of every other
        task's windows — a task with no archives yet, or one that never pays
        a given hotkey, must not touch that hotkey's EMA. Each task's own
        ``rewards_by_hotkey`` already sums to at most that task's configured
        emission share (``window_pool``), so its own EMA sums to at most that
        share too; the combined total across tasks is therefore at most one
        pool when shares are configured correctly, and whatever is not paid
        burns.

        ``caps`` is what the registry says each task may pay, and it is
        enforced HERE because this is where money is assigned. The producing
        validator's ``window_pool`` binds only itself: a box running a stale
        image, or one whose task was declared at a lower cap after it started,
        archives a full pool regardless. Clamping per task before combining
        keeps that task inside its own declared budget instead of letting the
        global backstop rescale every other task's miners to pay for it. A
        task with no declared cap (the legacy pre-registry fallback) is not
        clamped, so ``default`` alone is byte-for-byte unchanged.

        The global clamp at the end stays as a backstop against a
        misconfigured sum of shares exceeding one pool — it is logged, never
        silent, because it rescales every miner's emission.

        A period task (``periods``) is bounded by ``period_caps`` (its
        ``cp.pay_ceiling``) rather than its current cap when one is given: its
        current cap only prices work still to come.

        ``fixed_share`` above 0 (``constants.FIXED_SHARE`` once active): the
        tasks are clamped to ``1 - fixed_share`` instead of 1, each hotkey's
        cut added to ``overflow`` (the manual payout list), and ``fixed`` (the
        replayed fixed share, at most ``fixed_share``) is added after, never
        clamped. At 0 nothing changes.
        """
        by_task: dict[str, list[dict]] = {}
        for record in archives:
            by_task.setdefault(record.get("task_id", ""), []).append(record)

        combined: dict[str, float] = {}
        # Period-settled tasks arrive already replayed on their own clock. A
        # corpus task's window archives are no longer read (``submit_once``),
        # so for one of them nothing is added here; a caller that passes both
        # gets their sum. The cap and the floor apply to the sum, as to every task.
        periods = periods or {}
        for task_id in dict.fromkeys((*by_task, *periods)):
            ema = {}
            alpha = EMA_ALPHA
            for record in sorted(by_task.get(task_id, ()), key=lambda r: int(r["window_start"])):
                if record.get("window_status", "completed") == "aborted":
                    continue
                rewards: dict[str, float] = record.get("rewards_by_hotkey", {})
                all_hotkeys = set(ema) | set(rewards)
                for hk in all_hotkeys:
                    fraction = rewards.get(hk, 0.0)
                    ema[hk] = alpha * fraction + (1 - alpha) * ema.get(hk, 0.0)
                cutoff = 0.0 if task_id in service_tasks else 1e-6
                ema = {hk: v for hk, v in ema.items() if v > cutoff}
            for hk, v in (periods.get(task_id) or {}).items():
                ema[hk] = ema.get(hk, 0.0) + float(v)
            cap = None if caps is None else caps.get(task_id)
            if task_id in periods and period_caps is not None and task_id in period_caps:
                cap = period_caps[task_id]
            if cap is not None and task_id in periods:
                from reliquary.validator import corpus_periods as cp

                # Archives hold one cap each and up to CATCHUP_ENTRIES enter in
                # one period: a backlog paid back is that much at most, and
                # comes out of what would otherwise burn.
                cap = cap * cp.CATCHUP_ENTRIES
            ema = WeightOnlyValidator._clamp_to_cap(task_id, ema, cap)
            if floors is not None:
                start, threshold = floors.get(
                    task_id, (MIN_INCENTIVE_RAMP_START, MIN_INCENTIVE_SHARE)
                )
                if threshold > 0.0:
                    ema = WeightOnlyValidator._apply_min_incentive_share(
                        ema, start=start, threshold=threshold
                    )
            for hk, v in ema.items():
                combined[hk] = combined.get(hk, 0.0) + v

        total = sum(combined.values())
        if fixed_share > 0.0:
            return WeightOnlyValidator._with_fixed_share(combined, fixed or {}, fixed_share, overflow)
        if total > 1.0:
            logger.warning(
                "Combined EMA across tasks %s totals %.4f (> 1.0 pool); "
                "rescaling every hotkey proportionally — check that "
                "configured task emission shares sum to at most 1.0",
                sorted(by_task), total,
            )
            combined = {hk: v / total for hk, v in combined.items()}
        return combined

    @staticmethod
    def _with_fixed_share(tasks: dict[str, float], fixed: Mapping[str, float], share: float,
                          overflow: dict[str, float] | None) -> dict[str, float]:
        """The tasks clamped to ``1 - share`` (each hotkey's cut into ``overflow``), plus ``fixed`` unclamped."""
        limit = 1.0 - share
        total = sum(tasks.values())
        if total > limit:
            logger.warning("Combined EMA across tasks totals %.4f (> %.4f, the pool less the fixed share); "
                           "rescaling the tasks' hotkeys, the cut listed for the manual payout", total, limit)
            scale = limit / total
            scaled = {hk: v * scale for hk, v in tasks.items()}
            if overflow is not None:
                for hk, v in tasks.items():
                    overflow[hk] = overflow.get(hk, 0.0) + (v - scaled[hk])
            tasks = scaled
        fixed_total = sum(fixed.values())
        if fixed_total > share:       # float drift only: the split sums to the share at most
            fixed = {hk: v * share / fixed_total for hk, v in fixed.items()}
        combined = dict(tasks)
        for hk, v in fixed.items():
            if v > 0.0:
                combined[hk] = combined.get(hk, 0.0) + float(v)
        return combined

    @staticmethod
    def _clamp_to_cap(
        task_id: str, ema: dict[str, float], cap: float | None
    ) -> dict[str, float]:
        """One task's EMA, scaled down to the most that task may pay."""
        if cap is None:
            return ema
        share = sum(ema.values())
        if share <= cap:
            return ema
        logger.warning(
            "Task %r replays to %.4f of the pool but is declared at cap "
            "%.4f; scaling its miners down to its own budget rather than "
            "letting it dilute the other tasks",
            task_id, share, cap,
        )
        if cap <= 0.0 or share <= 0.0:
            return {}
        scale = cap / share
        return {hk: v * scale for hk, v in ema.items()}

    @staticmethod
    def _resolve_burn_uid(metagraph, hotkey_to_uid: dict) -> int:
        """Where the unpayable share goes.

        ``UID_BURN`` unset uses the owner hotkey carried by this exact
        metagraph snapshot. Missing owner state fails closed: paying a
        validator or a guessed UID is not burn.
        """
        # Lazy import so tests (and a redeploy-free env change) can rebind it.
        from reliquary.constants import UID_BURN as _uid_burn

        if _uid_burn is not None:
            return int(_uid_burn)
        owner_hotkey = getattr(metagraph, "owner_hotkey", None)
        if not isinstance(owner_hotkey, str) or not owner_hotkey:
            raise RuntimeError("subnet owner hotkey unavailable in metagraph")
        owner_uid = hotkey_to_uid.get(owner_hotkey)
        if owner_uid is None:
            raise RuntimeError(
                "subnet owner hotkey has no UID in the current metagraph"
            )
        return int(owner_uid)

    @staticmethod
    def _resolve_payout(metagraph, hotkey_to_uid: dict, epoch_block: int | None) -> tuple[int | None, float]:
        """Where the collector's part of the unpaid share goes, and that part:
        (its UID, the fraction), or (None, 0.0) for none.

        The fraction is the tier of ``PAYOUT_TIERS`` in effect for the epoch
        that ends at ``epoch_block`` (``payout_fraction``), read once here.
        ``PAYOUT_HOTKEY`` is resolved in this exact metagraph snapshot, as the
        owner's is. A hotkey with no UID here, the owner's, or held by the
        subnet owner's coldkey (the chain keeps an owner hotkey's incentive:
        routing to it would burn anyway) is refused loudly and its part burns:
        never a guessed UID. So is any hotkey when the snapshot does not name
        the subnet owner: the burn then fails closed, as without a collector.
        """
        # Imported here so tests can patch the code constants; nothing else sets them.
        from reliquary.constants import PAYOUT_HOTKEY as _hotkey
        from reliquary.constants import PAYOUT_TIERS as _tiers
        from reliquary.constants import payout_fraction

        fraction = payout_fraction(_tiers, epoch_block)
        if _hotkey is None or fraction <= 0.0:
            return None, 0.0
        uid = hotkey_to_uid.get(_hotkey)
        if uid is None:
            logger.error("payout hotkey %s has no UID in the current metagraph; its share burns", _hotkey)
            return None, 0.0
        owner_hotkey = getattr(metagraph, "owner_hotkey", None)
        owner_coldkey = getattr(metagraph, "owner_coldkey", None)
        if not (isinstance(owner_hotkey, str) and owner_hotkey and isinstance(owner_coldkey, str) and owner_coldkey):
            logger.error("the metagraph does not name the subnet owner: payout hotkey %s cannot be checked; its "
                         "share burns", _hotkey)
            return None, 0.0
        coldkeys = getattr(metagraph, "coldkeys", None)
        held_by = (dict(zip(metagraph.hotkeys, coldkeys)).get(_hotkey)
                   if isinstance(coldkeys, (list, tuple)) else None)
        if _hotkey == owner_hotkey or held_by == owner_coldkey:
            logger.error("payout hotkey %s is the subnet owner's (its coldkey): the chain keeps its "
                         "incentive; its share burns", _hotkey)
            return None, 0.0
        if not isinstance(held_by, str) or not held_by:
            logger.error("payout hotkey %s coldkey is unavailable in the current metagraph; its share burns", _hotkey)
            return None, 0.0
        return int(uid), fraction

    @staticmethod
    def _metagraph_block(metagraph) -> int | None:
        try:
            return int(getattr(metagraph, "block"))
        except (AttributeError, TypeError, ValueError):
            return None

    async def _submit_weights(
        self,
        subtensor,
        miner_weights: dict[str, float],
        *,
        fixed_weights: Mapping[str, float] | None = None,
        fixed_share: float = 0.0,
    ) -> bool:
        meta = await chain.get_metagraph(subtensor, self.netuid)
        hotkey_to_uid = dict(zip(meta.hotkeys, meta.uids))
        weights_by_uid: dict[int, float] = {}
        registered_total = 0.0
        registered_hotkey_count = 0
        omitted_total = 0.0
        for hk, w in miner_weights.items():
            if w <= 0:
                continue
            if hk not in hotkey_to_uid:
                omitted_total += w
                continue
            uid = int(hotkey_to_uid[hk])
            weights_by_uid[uid] = weights_by_uid.get(uid, 0.0) + w
            registered_total += w
            registered_hotkey_count += 1

        # The on-chain vector must conserve the full unit mass after filtering
        # against the current metagraph. Historical EMA belonging to a hotkey
        # that has since deregistered is no longer payable and therefore burns;
        # dropping it would make the vector sum below one and let chain-side
        # normalization redistribute that mass among remaining miners.
        burn_weight = max(0.0, 1.0 - registered_total)
        # What the collector's tier applies to: the whole unpaid share, or, with
        # the fixed share on, the part the tasks leave of 1 - fixed_share (the
        # fixed share's own unpaid part always burns).
        routable = burn_weight
        fixed_total = 0.0
        if fixed_share > 0.0:
            for hk, w in (fixed_weights or {}).items():
                if w <= 0:
                    continue
                if hk not in hotkey_to_uid:
                    omitted_total += w
                    continue
                uid = int(hotkey_to_uid[hk])
                weights_by_uid[uid] = weights_by_uid.get(uid, 0.0) + w
                fixed_total += w
            burn_weight = max(0.0, 1.0 - registered_total - fixed_total)
            routable = min(burn_weight, max(0.0, 1.0 - fixed_share - registered_total))
        payout_weight = 0.0
        if burn_weight > 0:
            # The collector, when one is set, takes its tier's fraction of the
            # unpaid share; the rest burns, exactly as when none is set. The
            # tier is the epoch's (its id is the block it ends at, the same for
            # every submission in it), so every validator switches together.
            epoch_block = (self._active_submit_epoch if self._active_submit_epoch is not None
                           else self._metagraph_block(meta))
            payout_uid, fraction = self._resolve_payout(meta, hotkey_to_uid, epoch_block)
            if payout_uid is not None:
                payout_weight = routable * fraction
                weights_by_uid[payout_uid] = (
                    weights_by_uid.get(payout_uid, 0.0) + payout_weight
                )
            if burn_weight - payout_weight > 0:
                burn_uid = self._resolve_burn_uid(meta, hotkey_to_uid)
                weights_by_uid[burn_uid] = (
                    weights_by_uid.get(burn_uid, 0.0) + burn_weight - payout_weight
                )
        if not weights_by_uid:
            logger.info("No non-zero weights to submit; nothing to do.")
            return True

        uids = list(weights_by_uid)
        weight_vals = [weights_by_uid[uid] for uid in uids]
        if self.signer_client is None:
            submitted = await chain.set_weights(
                subtensor, self.wallet, self.netuid, uids, weight_vals,
            )
        else:
            if self._active_submit_epoch is None:
                raise RuntimeError("remote signer weight submission requires epoch_id")
            submitted = await self.signer_client.set_weights(
                epoch_id=self._active_submit_epoch,
                netuid=self.netuid,
                uids=uids,
                weights=weight_vals,
            )
        if submitted:
            logger.info(
                "Submitted weights: %d registered miners "
                "(miner_total=%.4f, omitted=%.4f), burn=%.4f (to the collector: %.4f)%s",
                registered_hotkey_count,
                registered_total,
                omitted_total,
                burn_weight - payout_weight,
                payout_weight,
                f", fixed share {fixed_total:.4f} of {fixed_share:.4f}" if fixed_share > 0.0 else "",
            )
        return submitted
