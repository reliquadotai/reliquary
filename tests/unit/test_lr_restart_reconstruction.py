"""LR schedule position survives restarts via the EXACT step counter
recorded in the checkpoint profile at publish — never derived from
checkpoint numbers (this run inherited its counter across a weight reset;
publish cadence changed across protocol versions). Fail-closed: missing
field or foreign run id => full warmup, exactly like before the feature.
"""
import json

from reliquary.constants import TRAINING_RUN_ID
from reliquary.validator.checkpoint_profile import (
    CHECKPOINT_PROFILE_NAME, active_checkpoint_profile,
    validate_checkpoint_profile, write_checkpoint_profile,
)


def test_profile_roundtrip_records_and_restores_step(tmp_path):
    write_checkpoint_profile(tmp_path, extra={"lr_schedule_step": 337})
    value = validate_checkpoint_profile(tmp_path, required=True)
    assert value["lr_schedule_step"] == 337
    assert value["training_run_id"] == TRAINING_RUN_ID


def test_profile_validation_tolerates_legacy_without_new_fields(tmp_path):
    legacy = active_checkpoint_profile()
    legacy.pop("training_run_id")
    (tmp_path / CHECKPOINT_PROFILE_NAME).write_text(json.dumps(legacy))
    value = validate_checkpoint_profile(tmp_path, required=True)
    assert value is not None
    assert value.get("lr_schedule_step") is None
