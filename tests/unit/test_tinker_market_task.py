import pytest

from reliquary.shared.task_registry import validate_entry
from reliquary.tinker_market.task import build_tinker_task_entry, tinker_task
from reliquary.validator.corpus_hot_jobs import OTHER_MODEL, order_entry_screen


def _entry(**kw):
    return build_tinker_task_entry(**{"task_id": "order-tinker-qwen3-8b", "job_id": "order-tinker-qwen3-8b",
                                      "model_id": "Qwen/Qwen3-8B", "model_revision": "main", "cap": 0.05} | kw)


def test_a_tinker_market_is_a_corpus_task_settled_by_period():
    entry = _entry(audit_params={"audit_ban_after_failures": 2})
    validate_entry(entry)
    task = tinker_task(entry)
    assert (task.job_id, task.cap, task.max_price, task.open) == ("order-tinker-qwen3-8b", 0.05, None, True)
    assert task.audit_params == {"audit_ban_after_failures": 2}


def test_only_a_tinker_job_id_makes_a_tinker_market():
    with pytest.raises(ValueError, match="not a Tinker market job"):
        _entry(job_id="order-gen-x")


def test_the_corpus_control_leaves_a_tinker_market_to_its_market():
    screened = order_entry_screen(_entry())
    assert screened is not None and screened[0] == OTHER_MODEL


def test_every_served_base_runs_on_one_card_under_its_own_miles_type():
    from reliquary.tinker_market.task import TINKER_MODEL_TYPES
    from reliquary.trainer.miles_gateway import miles_model_type, miles_settings

    for model, model_type in TINKER_MODEL_TYPES.items():
        assert miles_model_type(model) in (None, model_type)
        env = {"RELIQUARY_MILES_LAUNCHER": "run.py", "RELIQUARY_MILES_OUTPUT_DIR": "/out", "RELIQUARY_MILES_GPUS": "1",
               "RELIQUARY_MILES_TP": "1", "RELIQUARY_MILES_MODEL_TYPE": model_type}
        settings = miles_settings(env, base_model=model)
        assert (settings["model_type"], settings["tp"], settings["gpus"]) == (model_type, 1, 1)
