import hashlib

import pytest

from reliquary.lora_rl.keys import loop_key, loop_key_sha256, loop_secret
from reliquary.tinker_market.__main__ import Pay
from reliquary.tinker_market.task import build_tinker_task_entry, tinker_task

SECRET = b"s" * 32
TASK = "order-tinker-a"


def test_loop_key_is_stable_and_task_bound():
    key = loop_key(SECRET, TASK)
    assert key == loop_key(SECRET, TASK)
    assert key != loop_key(SECRET, "order-tinker-b")
    assert key.startswith("tml-") and len(key) == 68
    assert loop_key_sha256(key) == hashlib.sha256(key.encode()).hexdigest()


def test_short_secret_refused():
    with pytest.raises(ValueError):
        loop_secret({"RELIQUARY_LORA_LOOP_KEY_SECRET": "x" * 31})
    assert loop_secret({}) is None
    assert loop_secret({"RELIQUARY_LORA_LOOP_KEY_SECRET": "x" * 32}) == b"x" * 32


def _pay(order, secret=SECRET):
    entry = build_tinker_task_entry(task_id=TASK, job_id=TASK, model_id="Qwen/Qwen3-8B", model_revision="main",
                                    cap=0.05, overrides={"training_order": order} if order is not None else None)
    return Pay(tinker_task(entry), records=None, archives=None, oldest_pending=lambda: None, loop_secret=secret)


def test_config_lists_loop_digest_for_managed_only():
    managed = _pay({"mode": "lora", "lora": {"environments": []}})
    assert managed.config()["api_key_sha256s"] == [loop_key_sha256(loop_key(SECRET, TASK))]
    assert loop_key(SECRET, TASK) not in str(managed.config())
    assert _pay({"mode": "lora"}).config()["api_key_sha256s"] == []
    assert _pay(None).config()["api_key_sha256s"] == []


def test_managed_config_without_a_secret_lists_no_key():
    # fails closed: the pod refuses to start on an empty key list
    assert _pay({"mode": "lora", "lora": {}}, secret=None).config()["api_key_sha256s"] == []


def test_fingerprint_tells_secrets_apart_without_revealing_them():
    from reliquary.lora_rl.keys import runner_mismatch, secret_fingerprint

    fp = secret_fingerprint(SECRET)
    assert len(fp) == 16 and fp == secret_fingerprint(SECRET) and fp != secret_fingerprint(b"t" * 32)
    assert SECRET.decode() not in fp
    assert runner_mismatch({"key_fingerprint": fp}, SECRET) is None
    assert "fingerprint" in runner_mismatch({"key_fingerprint": secret_fingerprint(b"t" * 32)}, SECRET)
    assert runner_mismatch({"key_fingerprint": None}, SECRET) is None      # an older runner: nothing to compare
    assert runner_mismatch(None, SECRET) is None
    assert runner_mismatch({"key_fingerprint": fp}, None) is not None


def test_keys_main_prints_the_fingerprint(capsys):
    from reliquary.lora_rl.keys import main, secret_fingerprint

    assert main({"RELIQUARY_LORA_LOOP_KEY_SECRET": SECRET.decode()}) == 0
    assert capsys.readouterr().out.strip() == secret_fingerprint(SECRET)
    assert main({}) == 1


def test_a_managed_market_without_a_secret_stops_at_start():
    from reliquary.tinker_market.__main__ import managed_loop_secret

    managed = _pay({"mode": "lora", "lora": {"environments": []}}).task
    with pytest.raises(SystemExit, match="RELIQUARY_LORA_LOOP_KEY_SECRET"):
        managed_loop_secret(managed, {})
    assert managed_loop_secret(managed, {"RELIQUARY_LORA_LOOP_KEY_SECRET": SECRET.decode()}) == SECRET
    byol = _pay({"mode": "lora"}).task
    assert managed_loop_secret(byol, {}) is None
    assert managed_loop_secret(_pay(None).task, {}) is None


def test_a_managed_market_logs_a_secret_mismatch_with_the_loop_runner(monkeypatch):
    import asyncio
    import json

    from reliquary.lora_rl.keys import secret_fingerprint
    from reliquary.lora_rl.status import RUNNER_STATUS_KEY
    from reliquary.tinker_market import __main__ as market
    from reliquary.tinker_market.__main__ import check_loop_runner

    errors = []
    monkeypatch.setattr(market.logger, "error", lambda msg, *a: errors.append(msg % a))

    def getter(fp):
        async def get(key):
            assert key == RUNNER_STATUS_KEY
            return json.dumps({"available": True, "key_fingerprint": fp}).encode()
        return get

    managed = _pay({"mode": "lora", "lora": {"environments": []}}).task
    assert asyncio.run(check_loop_runner(managed, SECRET, getter(secret_fingerprint(SECRET)))) is None
    assert asyncio.run(check_loop_runner(managed, SECRET, getter(secret_fingerprint(b"t" * 32))))
    assert len(errors) == 1 and "RELIQUARY_LORA_LOOP_KEY_SECRET differs" in errors[0]
    assert asyncio.run(check_loop_runner(_pay({"mode": "lora"}).task, SECRET,
                                         getter(secret_fingerprint(b"t" * 32)))) is None
