"""Private order telemetry is bounded, immutable and isolated from the legacy shared run."""

import sys
import threading
from types import SimpleNamespace

import pytest

from reliquary.shared.private_training_wandb import private_wandb_run_id  # noqa: E402

ORDER, TASK = "order-a", "training-task-a"


def identity():
    return {"order_id": ORDER, "task_id": TASK, "entity": "private-team",
            "project": "customer-training", "run_id": private_wandb_run_id(ORDER, TASK)}


def configuration():
    i = identity()
    return {"order_id": ORDER, "task_id": TASK,
            "wandb": {key: i[key] for key in ("entity", "project", "run_id")}}


def environment():
    return {"RELIQUARY_TRAINING_WANDB": "on", "RELIQUARY_ORDER_ID": ORDER,
            "RELIQUARY_TASK_ID": TASK, "WANDB_ENTITY": "private-team",
            "WANDB_PROJECT": "customer-training", "WANDB_API_KEY": "synthetic-writer-key"}


class FakeRun:
    def __init__(self, i, config, *, step=0, log_block=None, log_error=False):
        self.id, self.entity, self.project = i["run_id"], i["entity"], i["project"]
        self.config, self.step = dict(config), step
        self.log_block, self.log_error = log_block, log_error
        self.logs, self.finished = [], False
        self.logged = threading.Event()

    def log(self, values, *, step, commit):
        if self.log_block is not None:
            self.log_block.wait(3)
        if self.log_error:
            raise RuntimeError("synthetic SDK failure")
        self.logs.append((dict(values), step, commit))
        self.logged.set()

    def finish(self):
        self.finished = True


def sdk(monkeypatch, *, init_block=None, log_block=None, log_error=False, step=0, mismatch=False):
    fake = SimpleNamespace(init_calls=[], run=None, init_started=threading.Event(), initialized=threading.Event())

    def init(**kwargs):
        fake.init_calls.append(kwargs)
        fake.init_started.set()
        if init_block is not None:
            init_block.wait(3)
        fake.run = FakeRun(identity(), kwargs["config"], step=step, log_block=log_block, log_error=log_error)
        if mismatch:
            fake.run.config["reliquary_task_id"] = "another-task"
        fake.initialized.set()
        return fake.run

    fake.init = init
    fake.Settings = lambda **kwargs: SimpleNamespace(**kwargs)
    # Unexpected module-global logging would bypass the dedicated run binding.
    fake.log = lambda *a, **kw: pytest.fail("private metrics reached shared wandb.log")
    monkeypatch.setitem(sys.modules, "wandb", fake)
    return fake


def enable(monkeypatch):
    for key, value in environment().items():
        monkeypatch.setenv(key, value)


@pytest.mark.parametrize("order,task", [("a\nb", TASK), ("é", TASK), (ORDER, "task/other"),
                                        ("", TASK), (ORDER, ""), (None, TASK), (ORDER, True)])
def test_invalid_identity_cannot_select_a_run(order, task):
    with pytest.raises(ValueError):
        private_wandb_run_id(order, task)
