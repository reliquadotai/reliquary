"""``RELIQUARY_TRAINER_BACKEND=miles``: settings, gateway launch and the async trainer's wiring."""
import os
import sys
from pathlib import Path

import pytest

from reliquary.trainer.miles_gateway import GatewayProcess, miles_settings  # noqa: E402

ENV = {"RELIQUARY_MILES_LAUNCHER": "/opt/lab/serve_tinker_full.py", "RELIQUARY_MILES_MODEL_TYPE": "qwen3.5-9B",
       "RELIQUARY_MILES_OUTPUT_DIR": "/data/miles"}
CARDS = {"RELIQUARY_MILES_GPUS": "8"}                   # settings never count the host's cards here


@pytest.mark.parametrize("missing", sorted(ENV))
def test_settings_require_launcher_model_type_and_output(missing):
    """The model type is required only when no model name gives it (``test_miles_defaults``)."""
    env = {k: v for k, v in ENV.items() if k != missing}
    with pytest.raises(ValueError, match=missing):
        miles_settings({**env, **CARDS})


def test_a_stale_ready_line_is_not_readiness(tmp_path):
    (tmp_path / "gw.log").write_text("tinker gateway serving on 0.0.0.0:1\n")        # the previous run's
    script = tmp_path / "slow.py"
    script.write_text("import time\ntime.sleep(60)\n")
    gateway = GatewayProcess([sys.executable, str(script)], log_path=tmp_path / "gw.log", env=dict(os.environ),
                             cleanup=lambda: None, healthy=lambda: True)
    with pytest.raises(RuntimeError, match="not ready"):
        gateway.wait_ready(timeout_s=1.5, poll_s=0.1)


def test_ready_waits_for_the_health_route(tmp_path):
    script = tmp_path / "gw.py"
    script.write_text("print('tinker gateway serving on 0.0.0.0:1', flush=True)\nimport time\ntime.sleep(60)\n")
    answers = iter([False, False, True])
    gateway = GatewayProcess([sys.executable, str(script)], log_path=tmp_path / "gw.log", env=dict(os.environ),
                             cleanup=lambda: None, healthy=lambda: next(answers))
    gateway.wait_ready(timeout_s=20, poll_s=0.05)
    gateway.stop()
    with pytest.raises(StopIteration):
        next(answers)


def test_gateway_waits_for_readiness_and_stops(tmp_path):
    script = tmp_path / "fake_gateway.py"
    script.write_text("import time\nprint('booting', flush=True)\ntime.sleep(0.3)\n"
                      "print('tinker gateway serving on 0.0.0.0:1', flush=True)\ntime.sleep(60)\n")
    stops = []
    gateway = GatewayProcess([sys.executable, str(script)], log_path=tmp_path / "gw.log", env=dict(os.environ),
                             cleanup=lambda: stops.append(1), healthy=lambda: True)
    gateway.wait_ready(timeout_s=20, poll_s=0.1)
    gateway.stop()
    assert gateway.process.poll() is not None and stops == [1]


def test_gateway_that_dies_raises(tmp_path):
    script = tmp_path / "dies.py"
    script.write_text("raise SystemExit(3)\n")
    gateway = GatewayProcess([sys.executable, str(script)], log_path=tmp_path / "gw.log", env=dict(os.environ),
                             cleanup=lambda: None)
    with pytest.raises(RuntimeError, match="exited"):
        gateway.wait_ready(timeout_s=20, poll_s=0.1)


def test_a_dead_gateway_fails_the_wait_instead_of_hanging():
    import concurrent.futures

    from reliquary.trainer.miles_gateway import WatchedClient

    class Pending:
        def result(self, timeout=None):
            raise concurrent.futures.TimeoutError()

    class Done:
        def result(self, timeout=None):
            return "ok"

    class Client:
        model_id = "m"

        def forward(self, *a):
            return Pending()

        def optim_step(self, *a):
            return Done()

    alive = iter([True, True, False])
    client = WatchedClient(Client(), alive=lambda: next(alive), poll_s=0.01)
    assert client.optim_step().result() == "ok" and client.model_id == "m"
    with pytest.raises(RuntimeError, match="gateway exited"):
        client.forward().result()
