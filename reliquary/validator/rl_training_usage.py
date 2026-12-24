"""Final training usage from a drained book and a supervisor-owned stopped runtime.

This is a customer billing metric, not a claim about miner USD cost or chain settlement.
No live polling observation, process PID alone or registry retirement can mint final usage.
"""
from __future__ import annotations

import errno
import json
import os
import re
from dataclasses import asdict
from decimal import Decimal, InvalidOperation

from reliquary.protocol.release_contract import canonical_json_bytes, canonical_sha256

USAGE_SCHEMA = "reliquary/rl-training-usage/v1"
BILLING_BASIS = "matched_token_ceiling_and_trainer_time_v1"
TOKEN_METRIC = "gross_matched_token_equivalents_v1"
TRAINER_METRIC = "owned_process_elapsed_ms_v1"
MAX_SAFE_INTEGER = 2**53 - 1
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,159}\Z")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_TABLES = {"rl_lease_meta", "rl_leases", "rl_buffer", "rl_audits", "rl_groups", "rl_events",
           "rl_accruals", "rl_pay_cursor"}
_RECEIPT_KEYS = {"schema", "billing_basis", "token_metric", "trainer_metric", "task_id", "training_id",
                 "order_sha256", "quote_id", "quote_sha256", "run_id", "runtime_id", "final", "drained",
                 "matched_tokens", "trainer_active_ms", "finished_at", "event_cursor", "accrual_count",
                 "consumption_sha256", "termination_sha256", "checkpoint"}


class UsageNotFinal(ValueError):
    """The available evidence cannot establish final, bound usage."""


def _integer(value, label: str, *, positive: bool = False) -> int:
    if type(value) is not int or not (1 if positive else 0) <= value <= MAX_SAFE_INTEGER:
        raise UsageNotFinal(f"invalid {label}")
    return value


def _decimal(value, label: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise UsageNotFinal(f"invalid {label}")
    try:
        result = Decimal(str(value))
    except InvalidOperation as exc:
        raise UsageNotFinal(f"invalid {label}") from exc
    if not result.is_finite() or result < 0:
        raise UsageNotFinal(f"invalid {label}")
    return result


def _identifier(value, label: str) -> str:
    if not isinstance(value, str) or not _IDENTIFIER.fullmatch(value):
        raise UsageNotFinal(f"invalid {label}")
    return value


def _digest(value, label: str) -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise UsageNotFinal(f"invalid {label}")
    return value


def stopped_document(stopped, *, verify_process_groups: bool = True) -> dict:
    """Validate the private supervisor witness and return its canonical termination commitment."""
    from reliquary.rl_orders.supervisor import StoppedRuntime

    if not isinstance(stopped, StoppedRuntime):
        raise UsageNotFinal("stopped runtime witness required")
    if stopped.backend != "single" or stopped.process_scope != "local-cgroup-v2-v1":
        raise UsageNotFinal("runtime process scope is not qualified")
    if stopped.cgroup_id != stopped.runtime_id:
        raise UsageNotFinal("runtime cgroup identity changed")
    _integer(stopped.trainer_elapsed_ns, "trainer elapsed nanoseconds")
    if stopped.latest_checkpoint is not None:
        _integer(stopped.latest_checkpoint, "stopped checkpoint")
    processes = list(stopped.processes)
    if len(processes) != 2 or {process.role for process in processes} != {"controller", "trainer"}:
        raise UsageNotFinal("both owned processes must be reaped")
    if len({process.pid for process in processes}) != 2 or len({process.pgid for process in processes}) != 2:
        raise UsageNotFinal("owned process identities overlap")
    starts, stops, records = [], [], []
    for process in sorted(processes, key=lambda process: process.role):
        _integer(process.pid, "process pid", positive=True)
        _integer(process.pgid, "process group", positive=True)
        _identifier(process.start_id, "process start identity")
        if type(process.returncode) is not int:
            raise UsageNotFinal("process wait is incomplete")
        started, ended = _decimal(process.started_at, "process start"), _decimal(process.stopped_at, "process stop")
        if ended < started:
            raise UsageNotFinal("process timing changed")
        starts.append(started)
        stops.append(ended)
        if verify_process_groups:
            try:
                os.killpg(process.pgid, 0)
            except ProcessLookupError:
                pass
            except OSError as exc:
                if exc.errno != errno.ESRCH:
                    raise UsageNotFinal("process group absence is unconfirmed") from exc
            else:
                raise UsageNotFinal("process group is still alive")
        records.append({**asdict(process), "started_at": str(started), "stopped_at": str(ended)})
    started, stopped_at = _decimal(stopped.started_at, "runtime start"), _decimal(stopped.stopped_at, "runtime stop")
    empty_at = _decimal(stopped.cgroup_empty_at, "cgroup empty time")
    if started > min(starts) or stopped_at < max(stops) or empty_at < max(stops) or empty_at > stopped_at:
        raise UsageNotFinal("runtime termination timing changed")
    return {"task_id": stopped.task_id, "order_sha256": stopped.order_sha256,
            "run_id": stopped.run_id, "runtime_id": stopped.runtime_id, "backend": stopped.backend,
            "process_scope": stopped.process_scope, "cgroup_id": stopped.cgroup_id,
            "cgroup_empty_at": str(empty_at), "started_at": str(started), "stopped_at": str(stopped_at),
            "trainer_elapsed_ns": stopped.trainer_elapsed_ns, "processes": records}


def validate_usage_envelope(envelope) -> dict:
    """Validate the closed wire schema before reading a retained proof or publishing it."""
    if not isinstance(envelope, dict) or set(envelope) != {"receipt", "sha256"}:
        raise UsageNotFinal("invalid usage envelope")
    receipt = envelope["receipt"]
    if not isinstance(receipt, dict) or set(receipt) != _RECEIPT_KEYS:
        raise UsageNotFinal("invalid usage receipt keys")
    expected = {"schema": USAGE_SCHEMA, "billing_basis": BILLING_BASIS,
                "token_metric": TOKEN_METRIC, "trainer_metric": TRAINER_METRIC}
    if any(receipt[key] != value for key, value in expected.items()):
        raise UsageNotFinal("invalid usage metric or schema")
    if receipt["final"] is not True or receipt["drained"] is not True:
        raise UsageNotFinal("usage is not final")
    for key in ("task_id", "training_id", "quote_id", "run_id", "runtime_id"):
        _identifier(receipt[key], key)
    for key in ("order_sha256", "quote_sha256", "consumption_sha256", "termination_sha256"):
        _digest(receipt[key], key)
    for key in ("matched_tokens", "trainer_active_ms", "finished_at", "event_cursor", "accrual_count"):
        _integer(receipt[key], key)
    checkpoint = receipt["checkpoint"]
    if checkpoint is not None:
        if not isinstance(checkpoint, dict) or set(checkpoint) != {"version", "index_sha256"}:
            raise UsageNotFinal("invalid usage checkpoint reference")
        _integer(checkpoint["version"], "checkpoint version")
        _digest(checkpoint["index_sha256"], "checkpoint index digest")
    if _digest(envelope["sha256"], "usage receipt digest") != canonical_sha256(receipt):
        raise UsageNotFinal("invalid usage receipt digest")
    return json.loads(canonical_json_bytes(envelope))
