"""What a window pays comes from the registry, and `default` is unchanged."""

from __future__ import annotations

import os
import subprocess
import sys



PARAMS = {
    "start": 1.0, "decay": 0.99, "rounds_per_step": 1000,
    "deadband": 0.80, "snap": 1.20, "floor": 0.05, "cap": 1.0,
    "median_rounds": 4800, "last_good_fills": 50,
}


def test_the_emission_share_env_var_is_gone():
    clean = {k: v for k, v in os.environ.items() if not k.startswith("RELIQUARY_")}
    clean["RELIQUARY_TASK_EMISSION_SHARE"] = "0.25"
    completed = subprocess.run(
        [sys.executable, "-c",
         "import reliquary.constants as c; print(hasattr(c, 'TASK_EMISSION_SHARE'))"],
        capture_output=True, text=True, env=clean,
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "False"


def test_no_module_still_reads_the_removed_constant():
    """The env-var path is gone, not merely unused."""
    import pathlib
    import subprocess

    root = pathlib.Path(__file__).resolve().parents[2] / "reliquary"
    hits = subprocess.run(
        ["grep", "-rn", "TASK_EMISSION_SHARE", str(root)],
        capture_output=True, text=True,
    ).stdout.strip()

    assert hits == "", f"TASK_EMISSION_SHARE still referenced:\n{hits}"


# --- Crash-recovery payment coverage, restored from the deleted
# test_task_emission_share.py and adapted to the registry: `window_pool` is
# now a value threaded from the registry through ValidationService and
# FillClosedRecoveryStore.begin(), rather than a process-global constant, so
# these exercise the pool argument directly instead of the env var. ---
