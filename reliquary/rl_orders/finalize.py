"""Publish final usage and owned checkpoint bytes only after a stopped runtime is verified."""
from __future__ import annotations

from pathlib import Path

from reliquary.rl_orders.checkpoint_delivery import TrainingCheckpointStore
from reliquary.rl_orders.supervisor import _private_bytes, read_runtime_view
from reliquary.shared.strict_json import strict_json_loads
from reliquary.validator.rl_training_usage import validate_usage_envelope

COMPLETION_SCHEMA = "reliquary/training-completion/v1"
MAX_RECEIPT_BYTES = 64 * 1024


class FinalityUnavailable(ValueError):
    pass


class TrainingRuntimeStore:
    """Admin reads are scoped to registry tasks, never caller-supplied paths or R2 keys."""
    def __init__(self, root, *, checkpoint_store=None):
        self.root = Path(root)
        if not self.root.is_absolute() or self.root.is_symlink():
            raise ValueError("training runtime root must be an absolute private directory")
        self.checkpoints = checkpoint_store or TrainingCheckpointStore(self.root)

    def final(self, entry, *, verify_objects_until=None):
        order = entry.params.get("training_order") or {}
        folder = self.root / entry.task_id
        if folder.is_symlink():
            raise FinalityUnavailable("runtime task directory changed")
        try:
            completion = strict_json_loads(_private_bytes(folder / "completion.json", MAX_RECEIPT_BYTES))
        except FileNotFoundError:
            return None
        expected = {"schema", "task_id", "order_sha256", "quote_id", "quote_sha256", "run_id", "runtime_id",
                    "usage_sha256", "checkpoint_manifest_sha256"}
        if not isinstance(completion, dict) or set(completion) != expected or completion["schema"] != COMPLETION_SCHEMA:
            raise FinalityUnavailable("invalid training completion")
        try:
            usage = validate_usage_envelope(strict_json_loads(_private_bytes(folder / "usage.json", MAX_RECEIPT_BYTES)))
            manifest = self.checkpoints.load_manifest(entry.task_id, verify_objects_until=verify_objects_until)
            receipt = usage["receipt"]
            binding = {"task_id": entry.task_id,
                       **{key: order.get(key) for key in ("order_sha256", "quote_id", "quote_sha256")}}
            if (any(completion.get(key) != value or receipt.get(key) != value for key, value in binding.items())
                    or completion["usage_sha256"] != usage["sha256"] or manifest is None
                    or completion["checkpoint_manifest_sha256"] != manifest["manifest_sha256"]
                    or any(completion[key] != receipt[key] or manifest[key] != receipt[key]
                           for key in ("run_id", "runtime_id", "task_id", "order_sha256"))
                    or manifest["training_id"] != order.get("training_id")
                    or manifest["usage_sha256"] != usage["sha256"]
                    or receipt["checkpoint"] != {"version": manifest["checkpoint"]["version"],
                                                  "index_sha256": manifest["index_sha256"]}):
                raise FinalityUnavailable("final usage and checkpoint bindings differ")
            return {"usage": usage, "checkpoint": manifest}
        except (KeyError, TypeError, OSError, ValueError) as exc:
            raise FinalityUnavailable("training finality could not be verified") from exc

    def view(self, entry):
        final = self.final(entry)
        if final is not None:
            receipt = final["usage"]["receipt"]
            return {"runtime": {"state": "completed", "managed": True,
                                **{key: receipt[key] for key in ("task_id", "order_sha256", "run_id", "runtime_id")}},
                    "final_usage": final["usage"]}
        runtime = read_runtime_view(self.root, entry.task_id)
        if runtime.get("order_sha256") != (entry.params.get("training_order") or {}).get("order_sha256"):
            runtime = {"state": "unknown", "managed": False}
        return {"runtime": runtime, "final_usage": None}
