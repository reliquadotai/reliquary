"""A bad sandbox key disables the orchestrator instead of taking the market down."""
from __future__ import annotations

import logging
import os

import pytest

pytest.importorskip("reliquary_sandbox")

from tests.unit.test_base_market_runtime import _market, _task  # noqa: E402,F401


def _key(path, mode=0o600):
    from reliquary_sandbox.attest import generate_private_key_pem

    path.write_bytes(generate_private_key_pem())
    path.chmod(mode)
    return path


def _env(path):
    return {"RELIQUARY_SANDBOX_VALIDATOR_KEY_FILE": str(path), "RELIQUARY_SANDBOX_VALIDATOR_KEY_ID": "k1"}


def test_good_key_enables_the_orchestrator(tmp_path):
    from reliquary.sandbox.orchestrator import check_key, key_problem

    env = _env(_key(tmp_path / "k.pem"))
    assert key_problem(env) is None
    assert check_key(env)[0] is True


def test_key_owned_by_another_user_disables_with_reason(tmp_path, monkeypatch):
    from reliquary.sandbox.orchestrator import logger, orchestrator_status

    records: list[logging.LogRecord] = []

    class Grab(logging.Handler):
        def emit(self, record):
            records.append(record)

    handler = Grab(logging.ERROR)
    logger.addHandler(handler)
    monkeypatch.setattr(logger, "disabled", False)
    monkeypatch.setattr(logger, "level", logging.INFO)
    monkeypatch.setattr(logging.root.manager, "disable", 0)

    path = _key(tmp_path / "k.pem")
    monkeypatch.setattr(os, "geteuid", lambda: os.stat(path).st_uid + 1)
    try:
        sessions, status = orchestrator_status(_env(path), hotkey="5V")
    finally:
        logger.removeHandler(handler)
    assert sessions is None and status["enabled"] is False
    assert "owned by the current user" in status["reason"] and str(path) in status["reason"]
    assert any(r.levelno == logging.ERROR and str(path) in r.getMessage() for r in records)
    assert not any("PRIVATE KEY" in r.getMessage() for r in records)


def test_missing_and_bad_key_files_disable(tmp_path):
    from reliquary.sandbox.orchestrator import orchestrator_status

    sessions, status = orchestrator_status(_env(tmp_path / "absent.pem"), hotkey="5V")
    assert sessions is None and status["enabled"] is False and "absent.pem" in status["reason"]
    junk = tmp_path / "junk.pem"
    junk.write_text("not a key")
    junk.chmod(0o600)
    sessions, status = orchestrator_status(_env(junk), hotkey="5V")
    assert sessions is None and status["enabled"] is False
    loose = _key(tmp_path / "loose.pem", 0o644)
    assert orchestrator_status(_env(loose), hotkey="5V")[1]["enabled"] is False


def test_unset_settings_disable_cleanly():
    from reliquary.sandbox.orchestrator import orchestrator_status

    assert orchestrator_status({}, hotkey="5V") == (None, {"enabled": False, "reason": "no sandbox key settings"})


def test_market_serves_and_signals_the_reason(tmp_path):
    m = _market(tmp_path, {"o1": _task("o1")})
    m.sessions, m.orchestrator = None, {"enabled": False, "reason": "boom (key file /k)"}
    assert m.signals()["orchestrator"] == {"enabled": False, "reason": "boom (key file /k)"}
    assert m.signals()["episodes_cap"] == 0


def test_loop_readiness_reports_the_key_problem(tmp_path, monkeypatch):
    import importlib
    import importlib.util

    from reliquary.customer_env import hub
    from reliquary.lora_rl import supervisor as sup

    monkeypatch.setattr(hub, "hub", lambda: object())
    real = importlib.import_module
    monkeypatch.setattr(importlib, "import_module",
                        lambda name, *a: object() if name in sup.SANDBOX_RESOLVERS else real(name, *a))
    path = _key(tmp_path / "k.pem")
    env = _env(path)
    assert sup.sandbox_refusal(env) is None
    monkeypatch.setattr(os, "geteuid", lambda: os.stat(path).st_uid + 1)
    reason = sup.sandbox_refusal(env)
    assert reason is not None and "owned by the current user" in reason and str(path) in reason
    assert sup.sandbox_ready(env) is False


def test_check_key_cli(tmp_path, monkeypatch, capsys):
    from reliquary.sandbox.orchestrator import main

    path = _key(tmp_path / "k.pem")
    assert main(["check-key"], _env(path)) == 0
    assert "OK" in capsys.readouterr().out
    assert main(["check-key"], _env(tmp_path / "absent.pem")) == 1
    assert "absent.pem" in capsys.readouterr().err
    assert main(["check-key"], {}) == 1
