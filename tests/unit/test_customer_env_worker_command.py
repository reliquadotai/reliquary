import subprocess
import sys
import time

from reliquary.customer_env import worker
from reliquary.customer_env.worker import run_given_command


def test_a_command_after_the_module_replaces_the_worker():
    calls = []
    run_given_command(["sleep", "infinity"], execvp=lambda file, args: calls.append((file, args)))
    assert calls == [("sleep", ["sleep", "infinity"])]


def test_no_command_keeps_the_reward_worker():
    calls = []
    run_given_command([], execvp=lambda file, args: calls.append((file, args)))
    assert calls == []


def test_the_box_entrypoint_outlives_an_empty_stdin():
    """A Cathedral room: ENTRYPOINT + `sleep infinity`, stdin empty. PID 1 must stay up, not read EOF and exit."""
    proc = subprocess.Popen([sys.executable, "-I", worker.__file__, "sleep", "30"],
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        time.sleep(1.5)
        assert proc.poll() is None, proc.stderr.read()
        with open(f"/proc/{proc.pid}/cmdline", "rb") as f:
            assert f.read().split(b"\0")[0] == b"sleep"
    finally:
        proc.kill()
        proc.wait()
