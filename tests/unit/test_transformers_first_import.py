"""The first transformers names are resolved on one thread, before a process that loads tokenizers on
worker threads starts any (``hf_compat.bind_transformers_names``)."""

from __future__ import annotations

import ast
import logging
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

NAMES = ("AutoTokenizer", "PretrainedConfig", "PreTrainedModel")


def _fresh_interpreter(code: str) -> str:
    """What ``code`` prints in a new interpreter: a name once resolved stays resolved in this one."""
    root = Path(__file__).resolve().parents[2]
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300,
                          cwd=root, env={**os.environ, "PYTHONPATH": str(root)})
    assert done.returncode == 0, done.stderr[-2000:]
    return done.stdout.strip().splitlines()[-1]


def test_binding_resolves_the_names_read_on_worker_threads():
    """transformers resolves a name the first time it is read and keeps it in its module: once the three
    are there, reading one from a worker thread imports nothing."""
    out = _fresh_interpreter(f"""
import transformers
names = {NAMES!r}
before = [name for name in names if name in vars(transformers)]
from reliquary.shared.hf_compat import bind_transformers_names
bind_transformers_names()
after = [name for name in names if name in vars(transformers)]
print(before, after)
""")
    assert out == f"[] {list(NAMES)!r}"


def test_two_threads_read_their_first_names_together_once_bound():
    """What two orders wired together do in the judge: one thread loads a tokenizer while another imports
    the proof code. Unbound, one of the two imports fails; bound first, both succeed."""
    out = _fresh_interpreter("""
import threading
from reliquary.shared.hf_compat import bind_transformers_names
bind_transformers_names()
failures, together = [], threading.Barrier(2)

def tokenizer():
    together.wait()
    try:
        from transformers import AutoTokenizer  # noqa: F401
    except Exception as exc:
        failures.append(f"AutoTokenizer: {type(exc).__name__}: {exc}")

def proof_code():
    together.wait()
    try:
        from transformers import PretrainedConfig, PreTrainedModel  # noqa: F401
        import reliquary.protocol.tokens  # noqa: F401
    except Exception as exc:
        failures.append(f"proof code: {type(exc).__name__}: {exc}")

threads = [threading.Thread(target=tokenizer), threading.Thread(target=proof_code)]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()
print(failures)
""")
    assert out == "[]"


def test_the_judge_process_binds_them_before_its_loop(monkeypatch):
    """The judge is a fresh interpreter that loads each order's tokenizer on a worker thread."""
    from reliquary.shared import hf_compat, log_levels
    from reliquary.validator import corpus_split, order_judge_process

    calls = []

    async def run_order_judge(config):
        calls.append("judge")

    async def run_child(coroutine):
        calls.append("loop")
        await coroutine

    monkeypatch.setattr(hf_compat, "bind_transformers_names", lambda: calls.append("bind"))
    monkeypatch.setattr(order_judge_process, "run_order_judge", run_order_judge)
    monkeypatch.setattr(corpus_split, "_run_child", run_child)
    monkeypatch.setattr(corpus_split, "_set_parent_death_signal", lambda: None)
    monkeypatch.setattr(log_levels, "unmute_reliquary_loggers", lambda: None)
    monkeypatch.setattr(logging, "basicConfig", lambda **kwargs: None)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", ""))

    order_judge_process.judge_main(SimpleNamespace(parent_pid=os.getppid(), child_init=None))

    assert calls == ["bind", "loop", "judge"]


def test_the_order_control_binds_them_before_it_waits_on_anything():
    """The control wires its orders, and loads their tokenizers on worker threads, after its first await."""
    source = (Path(__file__).resolve().parents[2] / "reliquary" / "validator" / "eval_control.py").read_text()
    function = next(node for node in ast.walk(ast.parse(source))
                    if isinstance(node, ast.AsyncFunctionDef) and node.name == "run_eval_control")
    bound = [node.lineno for node in ast.walk(function) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Name) and node.func.id == "bind_transformers_names"]
    first_await = min(node.lineno for node in ast.walk(function) if isinstance(node, ast.Await))
    assert len(bound) == 1 and bound[0] < first_await
