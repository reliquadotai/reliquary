"""Validator-side wandb telemetry.

Opt-in: requires ``WANDB_API_KEY`` env var. Fails soft on any exception
and on missing ``wandb`` package. Never propagates to the validator main
loop. Run id is deterministic (``{hotkey[:8]}-{version}``) so restarts
resume the same wandb run; bump ``WANDB_TRAINING_VERSION`` (or set
``RELIQUARY_WANDB_VERSION``) to start a new run.

Without W&B, a row collected by ``hold`` / ``flush`` (the async trainer's step) still goes to the log as one
compact JSON line, ``telemetry step=<n> {...}``: step timings and token counts stay readable from the log alone.
"""

from __future__ import annotations

import logging
from typing import Any


logger = logging.getLogger(__name__)

_run: Any = None
_enabled: bool = False
_log_warned: bool = False  # suppress repeated log-path warnings
_held: dict | None = None  # rows collected between hold() and flush() (one row per async trainer step)
_private_mode = False
_private_writer: Any = None
