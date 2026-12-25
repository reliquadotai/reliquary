"""bittensor sets every logger existing when it is imported to CRITICAL; Reliquary's are
given back to the hierarchy so operator ALERTs reach the logs."""

import logging

import pytest

from reliquary.shared.log_levels import unmute_reliquary_loggers


def test_muted_reliquary_loggers_are_given_back_and_others_left_alone():
    muted = logging.getLogger("reliquary.validator.test_log_levels_probe")
    own_level = logging.getLogger("reliquary.validator.test_log_levels_warning")
    foreign = logging.getLogger("thirdparty.test_log_levels_probe")
    try:
        muted.setLevel(logging.CRITICAL)            # what bittensor's default logging does
        own_level.setLevel(logging.WARNING)
        foreign.setLevel(logging.CRITICAL)
        freed = unmute_reliquary_loggers()
        assert "reliquary.validator.test_log_levels_probe" in freed
        assert muted.level == logging.NOTSET
        assert own_level.level == logging.WARNING   # a level set on purpose is kept
        assert foreign.level == logging.CRITICAL
    finally:
        for logger in (muted, own_level, foreign):
            logger.setLevel(logging.NOTSET)


def test_bittensors_default_logging_mutes_what_was_imported_before_it():
    """The mechanism, as bittensor runs it (skipped without bittensor)."""
    btlogging = pytest.importorskip("bittensor.utils.btlogging")
    probe = logging.getLogger("reliquary.validator.test_log_levels_order")
    every = [l for l in logging.root.manager.loggerDict.values() if isinstance(l, logging.Logger)]
    saved = [(logger, logger.level) for logger in every]
    try:
        btlogging.logging.before_enable_default()   # the transition its import runs
        assert probe.level == logging.CRITICAL
        unmute_reliquary_loggers()
        assert probe.level == logging.NOTSET
    finally:
        for logger, level in saved:                 # the rest of the session is untouched
            logger.setLevel(level)


def test_the_rl_supervisor_logs_a_bill_still_open_a_day_after_though_a_registry_read_loads_bittensor(tmp_path):
    """The command in its own process, with its own supervisor: bittensor's import, at the first registry read,
    muted every line, and an alert that is not given the retirement time says nothing either. The final bill of an
    evaluation or a batch is kept in its state directory."""
    import json
    import subprocess
    import sys

    pytest.importorskip("bittensor")
    script = """
import sys, time
from types import SimpleNamespace
from reliquary.cli import main as cli
from reliquary.infrastructure import drand
from reliquary.validator import rl_supervisor

orders = {t: SimpleNamespace(task_id=t, status="retired", params=params, retired_at=1)
          for t, params in (("order-a", {"training_order": {}}), ("order-b", {"base_market": True}))}


def read_registry():
    import bittensor
    return orders


def one_tick(seconds):
    raise SystemExit


drand.get_current_chain = lambda: {"genesis_time": time.time() - 30 * 3600, "period": 3}
rl_supervisor.read_registry_entries, rl_supervisor.admin_final = read_registry, lambda entry: entry is orders["order-b"]
time.sleep = one_tick
sys.argv = ["reliquary", "rl", "supervise", "--map", sys.argv[1] + "/map.json", "--state-dir", sys.argv[1]]
cli.app()
"""
    run = subprocess.run([sys.executable, "-c", script, str(tmp_path)], capture_output=True, text=True, timeout=300)
    assert "order-a retired 30 h ago and its bill is still not final" in run.stderr, run.stderr[-2000:]
    assert json.loads((tmp_path / "final-bills.json").read_text()) == {"order-b": 1}
