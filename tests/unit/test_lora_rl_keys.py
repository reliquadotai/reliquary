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
